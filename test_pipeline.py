"""Contract checks for fixed-shape inference, scheduling and safe shutdown."""

import unittest
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ane_pipeline import Batch, ImagePipeline, block_indices
from ane_runtime import CoreMLLayers


class PipelineTests(unittest.TestCase):
    def test_validate_one_based_blocks(self):
        selector = SimpleNamespace(weights={"block3_residual": None})
        arch = SimpleNamespace(fast_patch_limit=576, selector=selector)
        tower = SimpleNamespace(encoder=SimpleNamespace(layers=range(16)))
        runner = SimpleNamespace(
            vision_arch=arch, model=SimpleNamespace(vision_tower=tower)
        )
        self.assertEqual(block_indices([4, 7, 16], runner), (3, 6, 15))
        for blocks in [[], [3], [17], [7, 7], [9, 7], [8.0]]:
            with self.assertRaises(ValueError):
                block_indices(blocks, runner)
        arch.selector = None
        with self.assertRaises(ValueError):
            block_indices([7], runner)

    def test_native_shape_guard(self):
        runtime = CoreMLLayers.__new__(CoreMLLayers)
        runtime.tokens = 16
        runtime._lock = Lock()
        runtime._handles = {6: 1}
        for array in (
            np.empty((1, 768, 16), np.float32),
            np.empty((1, 768, 8), np.float16),
            np.empty((1, 16, 768), np.float16).transpose(0, 2, 1),
        ):
            with self.assertRaises(ValueError):
                runtime.predict(6, array)
        runtime._handles.clear()
        with self.assertRaises(RuntimeError):
            runtime.predict(6, np.empty((1, 768, 16), np.float16))

    @patch("ane_runtime.vision_weights")
    @patch("ane_runtime.compile_mlp")
    @patch("ane_runtime._build_library")
    def test_native_model_lifetime(self, build, compile_mlp, _weights):
        model = Mock()
        model.get_compiled_model_path.return_value = "/compiled"
        supported = model, [("conv", "MLNeuralEngineComputeDevice")]
        unsupported = model, [("conv", "MLCPUComputeDevice")]
        compile_mlp.side_effect = [supported, supported, unsupported]
        lib = build.return_value
        lib.open_mlp.side_effect = [11, 12]
        runtime = CoreMLLayers(None, [4], 576)
        runtime.close()
        runtime.close()
        lib.close_mlp.assert_called_once_with(11)
        lib.close_mlp.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "block 7"):
            CoreMLLayers(None, [4, 6], 576)
        lib.close_mlp.assert_called_once_with(12)

    @patch("ane_pipeline.mx.eval")
    @patch("ane_pipeline.mx.array", side_effect=np.asarray)
    def test_interleaving_and_order(self, _array, _eval):
        pipeline = ImagePipeline.__new__(ImagePipeline)
        pipeline.indices = (6, 8)
        pipeline._coreml = Mock()
        pipeline._coreml.predict.side_effect = lambda i, x: x + i
        events = []

        def submit(batch):
            events.append((batch.ids[0], batch.stage))

        pipeline._submit = submit
        for overlap in (True, False):
            events.clear()
            batches = (
                Batch(ids, (30, 30), 0, (np.array(ids)[:, None],))
                for ids in ([2, 4], [0, 3], [1])
            )
            result = np.empty((5, 1))
            pipeline._schedule(batches, result, overlap)
            np.testing.assert_array_equal(result[:, 0], np.arange(5) + 14)
            self.assertEqual(pipeline.stats["coreml_predictions"], 10)
            self.assertEqual(pipeline.stats["gpu_only_images"], 0)
            self.assertEqual(events[1], (0, 0) if overlap else (2, 1))
            self.assertEqual(
                pipeline.stats["predictions_with_gpu_batch_submitted"] > 0, overlap
            )

    @patch("ane_pipeline.mx.async_eval")
    def test_unusual_grid_stays_on_gpu(self, async_eval):
        pipeline = ImagePipeline.__new__(ImagePipeline)
        pipeline.indices = (6, 8)
        pipeline.runner = Mock()
        pipeline.runner.vision_arch.fast_patch_limit = 576
        pipeline.runner._build_image_delimiters.return_value = ((2, 3), (4, 1))
        batch = Batch([0], (21, 21), 0, (np.zeros(1),))
        pipeline._submit(batch)
        self.assertEqual(batch.stage, 2)
        pipeline.runner._get_image_forward.assert_called_once_with(
            21, 21, (2, 3), (4, 1)
        )
        async_eval.assert_called_once()

    def test_empty_and_closed(self):
        pipeline = ImagePipeline.__new__(ImagePipeline)
        pipeline._coreml = Mock()
        pipeline.runner = Mock()
        pipeline.indices = (6,)
        pipeline._stages = {}
        pipeline.closed = False
        with pipeline:
            self.assertEqual(pipeline.encode_images([]).shape, (0, 768))
        pipeline._coreml.close.assert_called_once()
        with self.assertRaises(RuntimeError):
            pipeline.encode_images([])
