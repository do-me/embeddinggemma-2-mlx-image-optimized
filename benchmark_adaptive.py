"""Paired dense and adaptive runs on the Flickr8k test split."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from benchmark_retrieval import CAPTIONS, paired_stats, recall_hits
from fast_eg2_mlx import FastEmbeddingGemma2
from retrieval import query_bank_bias


def compare(runners, paths, text, tokens, passes, batch_size, bank=None):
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
    if bank is not None:
        add_calibration(results, embeddings, text, bank)
    return results


def add_calibration(results, embeddings, text, bank):
    text_bias = query_bank_bias(text, bank)
    calibrated = {}
    for name, vectors in embeddings.items():
        start = perf_counter()
        image_bias = query_bank_bias(vectors, bank)
        results[name]["image_bias_seconds"] = round(perf_counter() - start, 5)
        scores = vectors @ text.T
        calibrated[name] = recall_hits(
            scores - image_bias[:, None] - text_bias[None, :]
        )
    for name, hits in calibrated.items():
        results[name]["calibrated_vs_calibrated_dense"] = {
            key: paired_stats(hit, calibrated["dense"][key])
            for key, hit in hits.items()
        }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument(
        "--fast-limits",
        type=int,
        nargs="+",
        help="Run the fused fixed patch targets at 100 tokens instead of the fractional sweep",
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        help="Optional training caption bank for a separate calibrated comparison",
    )
    parser.add_argument(
        "--selector",
        type=Path,
        help="Compare a distilled selector at each fast patch limit",
    )
    parser.add_argument("--selector-mix", type=float, default=0.25)
    parser.add_argument(
        "--reference-selector",
        type=Path,
        help="Replace the heuristic baseline with a second checkpoint at the same patch limit",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("--passes must be positive")
    if args.selector and not args.fast_limits:
        parser.error("--selector requires --fast-limits")
    if args.reference_selector and not args.selector:
        parser.error("--reference-selector requires --selector")
    return args


def make_runners(args):
    runners = {"dense": FastEmbeddingGemma2()}
    if args.fast_limits:
        for limit in args.fast_limits:
            name = "reference" if args.reference_selector else "limit"
            runners[f"{name}_{limit}"] = FastEmbeddingGemma2(
                fast_patch_limit=limit,
                reduction_layer=1,
                patch_selector=args.reference_selector,
                selector_mix=args.selector_mix,
            )
            if args.selector:
                runners[f"learned_{limit}"] = FastEmbeddingGemma2(
                    fast_patch_limit=limit,
                    reduction_layer=1,
                    patch_selector=args.selector,
                    selector_mix=args.selector_mix,
                )
    else:
        for percent in (20, 25):
            runners[f"adaptive_{percent}_layer_2"] = FastEmbeddingGemma2(
                patch_reduction=percent / 100, reduction_layer=2
            )
    return runners


def main():
    args = parse_args()
    rows = pq.read_table(args.parquet).to_pylist()
    paths = [row["image"]["bytes"] for row in rows]
    captions = [row[f"caption_{i}"] for row in rows for i in range(CAPTIONS)]
    runners = make_runners(args)
    text = runners["dense"].encode_texts(
        captions, prompt_name="SearchQuery", batch_size=64
    )
    bank = None
    if args.train_csv:
        with args.train_csv.open(encoding="utf-8", newline="") as stream:
            training_queries = [row["caption_0"] for row in csv.DictReader(stream)]
        bank = runners["dense"].encode_texts(
            training_queries, prompt_name="SearchQuery", batch_size=64
        )
    results = {}
    for tokens in (100,) if args.fast_limits else (100, 140):
        results[tokens] = compare(
            runners, paths, text, tokens, args.passes, args.batch_size, bank
        )
    print(
        json.dumps(
            {
                "images": len(paths),
                "data": "intro/flickr8k "
                + ",".join(sorted({row["split"] for row in rows})),
                "selector_sha256": hashlib.sha256(
                    args.selector.read_bytes()
                ).hexdigest()
                if args.selector
                else None,
                "reference_selector_sha256": hashlib.sha256(
                    args.reference_selector.read_bytes()
                ).hexdigest()
                if args.reference_selector
                else None,
                "selector_mix": args.selector_mix if args.selector else None,
                "model": runners["dense"].repo_or_path,
                "prompt": "SearchQuery",
                "workers": 8,
                "reduction_layer": 1 if args.fast_limits else 2,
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
