"""Measure Metal activity in LiteRT or run an independent Core ML layer beside MLX."""

import argparse
import json
import os
import re
import select
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter, sleep

import numpy as np


def metal_times():
    """Read only this process's AGX Metal counters. An empty list means no records."""
    raw = subprocess.check_output(
        ["/usr/sbin/ioreg", "-r", "-c", "AGXDeviceUserClient", "-d", "1", "-l"],
        text=True,
    )
    return [
        int(value)
        for client in raw.split("+-o ")
        if f'"pid {os.getpid()},' in client
        for value in re.findall(r'"accumulatedGPUTime"=(\d+)', client)
    ]


def measure(label, function, count=None):
    """Run a fixed number of calls, or stop when the MLX parent signals."""
    before = metal_times()
    start = perf_counter()
    calls = 0
    while count is None or calls < count:
        if count is None and select.select([sys.stdin], [], [], 0)[0]:
            break
        function()
        calls += 1
    elapsed = perf_counter() - start
    return {
        "mode": label,
        "calls": calls,
        "seconds": elapsed,
        "metal_before": before,
        "metal_after": metal_times(),
    }


def trace_litert(path, rows):
    import litert_lm as lm

    images = [lm.Content.ImageBytes(row["image"]["bytes"]) for row in rows]
    texts = ["task: search result | query: " + row["caption_0"] for row in rows]
    options = lm.EmbeddingOptions(vision_tokens_per_image=100)
    with lm.EmbeddingEngine(
        str(path.resolve()),
        backend=lm.Backend.NPU(),
        vision_tokens_per_image=140,
        min_vision_tokens_per_image=140,
    ) as engine:
        batch = engine.compute_embedding_batch
        batch(images[:1], options)
        batch(texts[:1], options)
        return [
            measure("idle", lambda: sleep(2), 1),
            measure("image100", lambda: batch(images, options), 3),
            measure("text", lambda: batch(texts), 3),
            measure("image140", lambda: batch(images), 2),
            measure("idle", lambda: sleep(2), 1),
        ]


def compile_mlp(weights):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    from coremltools.models.compute_plan import MLComputePlan

    shape = (1, 768, 1, 576)
    spec = mb.TensorSpec(shape=shape, dtype=types.fp16)

    @mb.program(input_specs=[spec], opset_version=ct.target.iOS18)
    def mlp(x):
        gate = mb.conv(x=x, weight=weights["gate"])
        activated = mb.gelu(x=gate, mode="TANH_APPROXIMATION")
        hidden = mb.mul(x=activated, y=mb.conv(x=x, weight=weights["up"]))
        return mb.conv(x=hidden, weight=weights["down"])

    units = ct.ComputeUnit.CPU_AND_NE
    model = ct.convert(
        mlp,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_units=units,
        compute_precision=ct.precision.FLOAT16,
    )
    plan = MLComputePlan.load_from_path(
        model.get_compiled_model_path(), compute_units=units
    )
    devices = []
    for op in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage:
            devices.append(
                (op.operator_name, type(usage.preferred_compute_device).__name__)
            )
    x = np.random.default_rng(42).standard_normal(shape).astype(np.float16)
    return devices, lambda: model.predict({"x": x})


def coreml_worker(path):
    with np.load(path) as weights:
        devices, predict = compile_mlp(weights)
    for _ in range(4):
        if not all(np.isfinite(v).all() for v in predict().values()):
            raise ValueError("Nonfinite Core ML prediction")
    print(json.dumps({"compute_plan": devices}), flush=True)
    for line in sys.stdin:
        if line.strip() == "solo":
            stats = measure("coreml", predict, 2000)
        elif line.strip() == "start":
            print(json.dumps("ready"), flush=True)
            stats = measure("concurrent", predict)
            if sys.stdin.readline().strip() != "stop":
                raise ValueError("Expected stop after running Core ML")
        else:
            raise ValueError("Unknown worker command")
        print(json.dumps(stats), flush=True)


def save_weights(runner, path):
    import mlx.core as mx

    mlp = runner.model.vision_tower.encoder.layers[8].mlp
    weights = {}
    for name in ("gate", "up", "down"):
        weight = getattr(mlp, f"{name}_proj").linear.weight
        weights[name] = np.asarray(weight.astype(mx.float16))[:, :, None, None]
    np.savez(path, **weights)


def overlap(worker, runner, images):
    def send(command):
        print(command, file=worker.stdin, flush=True)
        return json.loads(worker.stdout.readline())

    def encode(inputs):
        return runner.encode_images(
            inputs, max_soft_tokens=100, batch_size=16, num_workers=8
        )

    record = json.loads(worker.stdout.readline())
    encode(images[:64])
    trials = [send("solo")]
    reference = None
    for concurrent in (False, True, True, False):
        if concurrent and send("start") != "ready":
            raise ValueError("Core ML worker failed to start")
        start = perf_counter()
        vectors = encode(images)
        elapsed = perf_counter() - start
        result = send("stop") if concurrent else {"mode": "mlx"}
        if reference is None:
            reference = vectors
        result["mlx_images_per_second"] = len(images) / elapsed
        result["max_abs_diff"] = float(np.max(np.abs(vectors - reference)))
        trials.append(result)
    trials.append(send("solo"))
    return {**record, "images": len(images), "trials": trials}


def run_control(python, rows):
    from compress_vision import load_bridge

    runner = load_bridge()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "mlp.npz"
        save_weights(runner, path)
        with subprocess.Popen(
            [python, __file__, "--worker", path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as worker:
            return overlap(worker, runner, [row["image"]["bytes"] for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--litert-model", type=Path)
    mode.add_argument("--coreml-python", type=Path)
    mode.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        coreml_worker(args.worker)
        return
    if not args.parquet:
        parser.error("Pass a Flickr8k parquet shard")
    import pyarrow.parquet as pq

    count = 16 if args.litert_model else 512
    rows = pq.read_table(args.parquet).slice(0, count).to_pylist()
    if len(rows) != count:
        parser.error(f"Need at least {count} rows")
    if args.litert_model:
        report = trace_litert(args.litert_model, rows)
    else:
        report = run_control(args.coreml_python, rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
