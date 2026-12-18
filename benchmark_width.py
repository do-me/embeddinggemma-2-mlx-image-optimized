"""Measure dense, reconstructed and width-pruned vision encoders on Flickr8k."""

import argparse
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
    reconstructed,
    training_slice,
)
from fast_eg2_mlx import FastEmbeddingGemma2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument(
        "--plans", nargs="+", choices=PLANS, default=["tapered", "hybrid"]
    )
    parser.add_argument(
        "--save-dir", type=Path, help="Cache fitted checkpoints for reuse"
    )
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("--passes must be positive")
    images = training_slice(args.train)
    runners = {"dense": FastEmbeddingGemma2(), "reconstructed": reconstructed()}
    start = perf_counter()
    grams = collect_grams(runners["reconstructed"], images)
    preparation = {"collect_grams": perf_counter() - start}
    for name in args.plans:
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
    rows = pq.read_table(args.evaluation).to_pylist()
    paths = [row["image"]["bytes"] for row in rows]
    captions = [row[f"caption_{i}"] for row in rows for i in range(CAPTIONS)]
    text = runners["dense"].encode_texts(
        captions, prompt_name="SearchQuery", batch_size=64
    )
    results = compare(runners, paths, text, 100, args.passes, 16)
    report = {
        "data": "intro/flickr8k " + ",".join(sorted({row["split"] for row in rows})),
        "training_images": len(images),
        "images": len(paths),
        "captions": len(captions),
        "prompt": "SearchQuery",
        "model": runners["dense"].repo_or_path,
        "max_soft_tokens": 100,
        "batch_size": 16,
        "workers": 8,
        "passes": args.passes,
        "scoring": "raw cosine",
        "preparation_seconds": preparation,
        "results": results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
