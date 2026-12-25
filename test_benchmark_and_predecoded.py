"""Regression tests for benchmark stock batching, RGBA pre_decoded, tar reads, and wheel config."""

from __future__ import annotations

import io
import tarfile
import tempfile
import tomllib
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import benchmark
from vision_ops import open_image_rgb, read_tar_members_grouped


class BenchmarkAndPredecodedTests(unittest.TestCase):
    def test_open_image_rgb_handles_rgba_and_grayscale(self) -> None:
        rgba = Image.new("RGBA", (32, 24), (10, 20, 30, 128))
        gray = Image.new("L", (32, 24), 120)
        rgb = Image.new("RGB", (32, 24), (10, 20, 30))
        self.assertEqual(open_image_rgb(rgba).mode, "RGB")
        self.assertEqual(open_image_rgb(gray).mode, "RGB")
        self.assertIs(open_image_rgb(rgb), rgb)

    def test_prepare_stock_inputs_uses_nested_images_and_guards_batch_and_patches(
        self,
    ) -> None:
        seen: dict[str, Any] = {}

        def ok_proc(**kwargs: Any) -> dict[str, Any]:
            seen.update(kwargs)
            n = len(kwargs["images"])
            return {
                "input_ids": np.zeros((n, 67), dtype=np.int32),
                "pixel_values": np.zeros((n, 630, 768), dtype=np.float32),
            }

        imgs = benchmark.make_synthetic_images(2, width=64, height=48)
        out = benchmark._prepare_stock_inputs(ok_proc, imgs, 70)
        self.assertEqual(seen["max_soft_tokens"], 70)
        self.assertTrue(seen["padding"])
        self.assertNotIn("image_max_soft_tokens", seen)
        self.assertEqual(len(seen["images"]), 2)
        self.assertTrue(all(isinstance(item, list) and len(item) == 1 for item in seen["images"]))
        self.assertEqual(out["input_ids"].shape, (2, 67))
        self.assertEqual(out["pixel_values"].shape, (2, 630, 768))

        def collapsed_proc(**kwargs: Any) -> dict[str, Any]:
            return {
                "input_ids": np.zeros((1, 133), dtype=np.int32),
                "pixel_values": np.zeros((2, 630, 768), dtype=np.float32),
            }

        with self.assertRaisesRegex(RuntimeError, "Expected batch size 2"):
            benchmark._prepare_stock_inputs(collapsed_proc, imgs, 70)

        def bad_patch_proc(**kwargs: Any) -> dict[str, Any]:
            return {
                "input_ids": np.zeros((1, 67), dtype=np.int32),
                "pixel_values": np.zeros((1, 2520, 768), dtype=np.float32),
            }

        with self.assertRaisesRegex(RuntimeError, "ignored max_soft_tokens=70"):
            benchmark._prepare_stock_inputs(bad_patch_proc, imgs[:1], 70)

    def test_cos_stats_rejects_shape_mismatch(self) -> None:
        a = np.ones((16, 4), dtype=np.float32) * 0.5
        b = np.ones((1, 4), dtype=np.float32) * 0.5
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            benchmark.cos_stats(a, b)
        stats = benchmark.cos_stats(a[:2], np.repeat(b, 2, axis=0))
        self.assertAlmostEqual(float(stats["mean_cos"]), 1.0, places=5)
        self.assertFalse(stats["has_nan"])

    def test_read_tar_members_grouped_preserves_duplicate_requests(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tar_path = root / "sample.tar"
            payload = b"hello-jpeg-bytes"
            with tarfile.open(tar_path, "w") as tf:
                info = tarfile.TarInfo(name="img0.jpg")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            res = read_tar_members_grouped(
                [(0, "sample.tar", "img0.jpg"), (1, "sample.tar", "img0.jpg")],
                root,
            )
            self.assertEqual(res, [(0, payload), (1, payload)])

    def test_wheel_only_includes_python_modules(self) -> None:
        cfg = tomllib.loads(
            (Path(__file__).resolve().parent / "pyproject.toml").read_text(
                encoding="utf-8"
            )
        )
        wheel = cfg["tool"]["hatch"]["build"]["targets"]["wheel"]
        self.assertIn("only-include", wheel)
        self.assertNotIn("packages", wheel)


if __name__ == "__main__":
    unittest.main()
