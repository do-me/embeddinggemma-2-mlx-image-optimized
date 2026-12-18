"""Measure dense, reconstructed and width-pruned vision encoders on Flickr8k."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import pyarrow.parquet as pq

from benchmark_adaptive import compare
from benchmark_retrieval import CAPTIONS
from compress_vision import (
    PLANS,
    apply_width,
    collect_grams,
    fit_width,
    load_bridge,
    reconstructed,
    training_slice,
)
from fast_eg2_mlx import FastEmbeddingGemma2


def measure(runners, evaluation, passes):
    rows = pq.read_table(evaluation).to_pylist()
    paths = [row["image"]["bytes"] for row in rows]
    captions = [row[f"caption_{i}"] for row in rows for i in range(CAPTIONS)]
    text = runners["dense"].encode_texts(
        captions, prompt_name="SearchQuery", batch_size=64
    )
    results = compare(runners, paths, text, 100, passes, 16)
    return {
        "data": "intro/flickr8k " + ",".join(sorted({row["split"] for row in rows})),
        "images": len(paths),
        "captions": len(captions),
        "prompt": "SearchQuery",
        "model": runners["dense"].repo_or_path,
        "max_soft_tokens": 100,
        "batch_size": 16,
        "workers": 8,
        "passes": passes,
        "scoring": "raw cosine",
        "results": results,
    }


def compare_bridge(path, evaluation, passes):
    runners = {
        "dense": FastEmbeddingGemma2(),
        "bridge_576": load_bridge(),
        "combined_576": load_bridge(path),
        "combined_544_magnitude": load_bridge(
            path, patch_limit=544, magnitude_aware=True
        ),
        "combined_512": load_bridge(path, patch_limit=512),
    }
    report = measure(runners, evaluation, passes)
    report["width_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "train", type=Path, nargs="?", help="Training shard for fitting new widths"
    )
    parser.add_argument(
        "--bridge-weights",
        type=Path,
        help="Reuse fitted widths with the bridge checkpoint instead of fitting",
    )
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--plans", nargs="+", choices=PLANS, default=None)
    parser.add_argument(
        "--save-dir", type=Path, help="Cache fitted checkpoints for reuse"
    )
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("--passes must be positive")
    if args.bridge_weights:
        if args.train or args.save_dir or args.plans:
            parser.error("--bridge-weights cannot be combined with training options")
        report = compare_bridge(args.bridge_weights, args.evaluation, args.passes)
        print(json.dumps(report, indent=2))
        return
    if args.train is None:
        parser.error("Provide a training shard or --bridge-weights")
    images = training_slice(args.train)
    runners = {"dense": FastEmbeddingGemma2(), "reconstructed": reconstructed()}
    start = perf_counter()
    grams = collect_grams(runners["reconstructed"], images)
    preparation = {"collect_grams": perf_counter() - start}
    for name in args.plans or ["tapered", "hybrid"]:
        runner = reconstructed()
        start = perf_counter()
        state = fit_width(runner, grams, PLANS[name])
        runners[name] = apply_width(runner, state)
        preparation[name] = perf_counter() - start
        if args.save_dir:
            args.save_dir.mkdir(parents=True, exist_ok=True)
            mx.save_safetensors(str(args.save_dir / f"{name}.safetensors"), state)
        print(f"Fitted {name} in {preparation[name]:.2f}s", file=sys.stderr, flush=True)
    del grams
    report = measure(runners, args.evaluation, args.passes)
    report["training_images"] = len(images)
    report["preparation_seconds"] = preparation
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
