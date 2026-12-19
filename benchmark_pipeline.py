"""Time the complete GPU/Neural Engine pipeline against the same model on MLX."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from ane_pipeline import DEFAULT_BLOCKS, ImagePipeline
from benchmark_retrieval import CAPTIONS, paired_stats, recall_hits
from compress_vision import load_bridge
from fast_eg2_mlx import FastEmbeddingGemma2


def timed_encode(operation, count):
    start = perf_counter()
    output = operation()
    elapsed = perf_counter() - start
    if output.shape != (count, 768) or not np.allclose(
        np.linalg.norm(output, axis=1), 1.0, atol=1e-5
    ):
        raise ValueError("Expected a finite unit embedding for every image")
    return output, round(count / elapsed, 3)


def compare(images, text, dense, pipeline, passes, serial):
    def gpu(model):
        return model.encode_images(
            images, max_soft_tokens=100, batch_size=16, num_workers=8
        )

    operations = {
        "dense": lambda: gpu(dense),
        "gpu": lambda: gpu(pipeline.runner),
        "overlap": lambda: pipeline.encode_images(images),
    }
    rates = {name: [] for name in operations}
    stats = []
    first = {}
    for trial in range(passes):
        for name in reversed(operations) if trial % 2 else operations:
            output, rate = timed_encode(operations[name], len(images))
            print(
                f"Pass {trial + 1} {name} {rate} images/s", file=sys.stderr, flush=True
            )
            rates[name].append(rate)
            if name == "overlap":
                if not pipeline.stats["coreml_predictions"]:
                    raise ValueError("No image used Core ML. Check the patch limit.")
                stats.append(pipeline.stats)
            first.setdefault(name, output)
            if not np.array_equal(output, first[name]):
                raise ValueError(f"{name} outputs changed between identical passes")
    results = {}
    baseline = recall_hits(first["dense"] @ text.T)
    for name, vectors in first.items():
        hits = recall_hits(vectors @ text.T)
        results[name] = {
            "images_per_second": rates[name],
            "median_images_per_second": median(rates[name]),
            "retrieval": {k: paired_stats(h, baseline[k]) for k, h in hits.items()},
        }
    results["overlap"]["schedule"] = stats
    results["overlap"]["mean_cosine_to_gpu"] = float(
        (first["gpu"] * first["overlap"]).sum(axis=1).mean()
    )
    if serial:
        other, rate = timed_encode(
            lambda: pipeline.encode_images(images, overlap=False), len(images)
        )
        diff = float(np.max(np.abs(other - first["overlap"])))
        results["serial"] = {
            "images_per_second": rate,
            "schedule": pipeline.stats,
            "max_abs_diff_to_overlap": diff,
        }
        print(
            f"Serial control {rate} images/s, max diff {diff}",
            file=sys.stderr,
            flush=True,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument(
        "--widths", type=Path, help="Optional width file produced by compress_vision.py"
    )
    parser.add_argument("--patches", type=int, default=576)
    parser.add_argument("--magnitude-aware", action="store_true")
    parser.add_argument("--blocks", type=int, nargs="+", default=DEFAULT_BLOCKS)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument(
        "--serial",
        action="store_true",
        help="Add one full serial pass after the timed comparison",
    )
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("--passes must be positive")
    rows = pq.read_table(args.parquet).to_pylist()
    if (
        len(rows) != 1000
        or {r["split"] for r in rows} not in ({"dev"}, {"test"})
        or len({r["image"]["path"] for r in rows}) != 1000
    ):
        parser.error("Use a complete 1,000-image Flickr8k development or test split")
    images = [r["image"]["bytes"] for r in rows]
    captions = [r[f"caption_{i}"] for r in rows for i in range(CAPTIONS)]
    dense = FastEmbeddingGemma2()
    text = dense.encode_texts(captions, prompt_name="SearchQuery", batch_size=64)
    runner = load_bridge(
        args.widths, patch_limit=args.patches, magnitude_aware=args.magnitude_aware
    )
    start = perf_counter()
    with ImagePipeline(runner, blocks=args.blocks) as pipeline:
        startup = perf_counter() - start
        results = compare(images, text, dense, pipeline, args.passes, args.serial)
    report = {
        "data": "intro/flickr8k " + rows[0]["split"],
        "model": dense.repo_or_path,
        "max_soft_tokens": 100,
        "images": len(images),
        "captions": len(captions),
        "prompt": "SearchQuery",
        "scoring": "raw cosine",
        "batch_size": 16,
        "workers": 8,
        "passes": args.passes,
        "patch_limit": args.patches,
        "magnitude_aware": args.magnitude_aware,
        "width_sha256": hashlib.sha256(args.widths.read_bytes()).hexdigest()
        if args.widths
        else None,
        "setup_seconds": startup,
        "compute_plan_by_block": pipeline.plans,
        "results": results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
