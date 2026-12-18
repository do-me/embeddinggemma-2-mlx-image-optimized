"""Paired dense and adaptive runs on the Flickr8k test split."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from benchmark_retrieval import CAPTIONS, paired_stats, recall_hits
from fast_eg2_mlx import FastEmbeddingGemma2


def compare(runners, paths, text, tokens, passes, batch_size):
    rates = {name: [] for name in runners}
    embeddings = {}
    for trial in range(passes):
        order = list(runners)
        if trial % 2:
            order.reverse()
        for name in order:
            start = perf_counter()
            vectors = runners[name].encode_images(
                paths, max_soft_tokens=tokens, batch_size=batch_size, num_workers=8
            )
            elapsed = perf_counter() - start
            rates[name].append(round(len(paths) / elapsed, 3))
            print(
                f"{tokens} tokens pass {trial + 1} {name} {rates[name][-1]} images/s",
                file=sys.stderr,
                flush=True,
            )
            if not np.isfinite(vectors).all():
                raise ValueError(f"Nonfinite embeddings at {tokens} tokens for {name}")
            embeddings.setdefault(name, vectors)

    dense = embeddings["dense"]
    baseline = recall_hits(dense @ text.T)
    results = {}
    for name, vectors in embeddings.items():
        hits = recall_hits(vectors @ text.T)
        results[name] = {
            "images_per_second": rates[name],
            "median_speedup": round(median(rates[name]) / median(rates["dense"]), 4),
            "median_images_per_second": round(median(rates[name]), 3),
            "mean_cosine": round(float((vectors * dense).sum(1).mean()), 6),
            "retrieval": {
                key: paired_stats(hit, baseline[key]) for key, hit in hits.items()
            },
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("--passes must be positive")
    rows = pq.read_table(args.parquet).to_pylist()
    paths = [row["image"]["bytes"] for row in rows]
    captions = [row[f"caption_{i}"] for row in rows for i in range(CAPTIONS)]
    runners = {
        "dense": FastEmbeddingGemma2(),
        "adaptive_20_layer_2": FastEmbeddingGemma2(
            patch_reduction=0.20, reduction_layer=2
        ),
        "adaptive_25_layer_2": FastEmbeddingGemma2(
            patch_reduction=0.25, reduction_layer=2
        ),
    }
    text = runners["dense"].encode_texts(
        captions, prompt_name="SearchQuery", batch_size=64
    )
    results = {}
    for tokens in (100, 140):
        results[tokens] = compare(
            runners, paths, text, tokens, args.passes, args.batch_size
        )
    print(
        json.dumps(
            {
                "images": len(paths),
                "data": "intro/flickr8k test",
                "model": runners["dense"].repo_or_path,
                "prompt": "SearchQuery",
                "workers": 8,
                "reduction_layer": 2,
                "attention_mass_correction": True,
                "captions": len(captions),
                "batch_size": args.batch_size,
                "passes": args.passes,
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
