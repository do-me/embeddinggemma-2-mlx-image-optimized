"""Measure paired Flickr8k retrieval changes against 280-token image embeddings."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from retrieval import query_bank_bias, refine_top1

CAPTIONS = 5
KS = (1, 5, 10)


def recall_hits(scores: np.ndarray) -> dict[str, np.ndarray]:
    """One row per image. Five consecutive text columns belong to that image."""
    n = len(scores)
    if scores.shape != (n, n * CAPTIONS):
        raise ValueError("Expected five captions per image")
    images = np.arange(n)
    i2t = np.argsort(-scores, axis=1, stable=True)[:, : max(KS)] // CAPTIONS
    t2i = np.argsort(-scores.T, axis=1, stable=True)[:, : max(KS)]
    matches = {
        "i2t": i2t == images[:, None],
        "t2i": t2i == np.repeat(images, CAPTIONS)[:, None],
    }
    return {
        f"{direction}_r{k}": hits[:, :k].any(axis=1).reshape(n, -1).mean(axis=1)
        for direction, hits in matches.items()
        for k in KS
    }


def paired_stats(current: np.ndarray, reference: np.ndarray) -> dict:
    """Resample images together with all of their captions, holding the gallery fixed."""
    delta = (current - reference) * 100
    rng = np.random.default_rng(42)
    samples = rng.choice(delta, (2000, len(delta)), replace=True).mean(axis=1)
    return {
        "recall_pct": round(float(current.mean() * 100), 3),
        "delta_pp": round(float(delta.mean()), 3),
        "paired_95pct_pp": np.percentile(samples, [2.5, 97.5]).round(3).tolist(),
    }


def shortlist_r1(scores: np.ndarray, reference: np.ndarray, k: int) -> float:
    """Simulate ranking only the short list with full-resolution image vectors."""
    candidates = np.argpartition(-scores, k - 1, axis=0)[:k]
    refined = np.take_along_axis(reference, candidates, axis=0)
    query = np.arange(scores.shape[1])
    top = candidates[refined.argmax(axis=0), query]
    return round(float((top == query // CAPTIONS).mean() * 100), 3)


def calibrated_report(
    scores: np.ndarray,
    images: np.ndarray,
    high_res: np.ndarray,
    text: np.ndarray,
    bank: np.ndarray,
    baseline: np.ndarray,
) -> dict:
    adjusted = scores.T - query_bank_bias(images, bank)
    candidates = np.argsort(-adjusted, axis=1, stable=True)[:, :5]
    shortlist = np.take_along_axis(adjusted, candidates, axis=1)
    margin = 0.02
    ambiguous = shortlist[:, 0] - shortlist[:, 1] < margin
    winners = refine_top1(
        text, candidates, shortlist, lambda ids: high_res[ids], margin=margin, bank=bank
    )
    target = np.arange(len(text)) // CAPTIONS

    def stats(ids: np.ndarray) -> dict:
        return paired_stats((ids == target).reshape(-1, CAPTIONS).mean(1), baseline)

    return {
        "calibrated_t2i_r1": stats(candidates[:, 0]),
        "simulated_refined_t2i_r1": stats(winners),
        "queries_refined": int(ambiguous.sum()),
        "unique_images_refined": int(np.unique(candidates[ambiguous]).size),
    }


def report(
    images: dict[int, np.ndarray], text: np.ndarray, bank: np.ndarray | None = None
) -> dict:
    reference = images[280] @ text.T
    baseline = recall_hits(reference)
    results = {}
    for budget, vectors in images.items():
        scores = vectors @ text.T
        hits = recall_hits(scores)
        results[budget] = {
            "mean_cosine_to_280": round(
                float((vectors * images[280]).sum(1).mean()), 6
            ),
            "retrieval": {
                key: paired_stats(hit, baseline[key]) for key, hit in hits.items()
            },
            "simulated_t2i_r1_after_280_rerank": {
                k: shortlist_r1(scores, reference, k)
                for k in (2, 5, 10)
                if k <= len(vectors)
            },
        }
        if bank is not None:
            results[budget].update(
                calibrated_report(
                    scores, vectors, images[280], text, bank, baseline["t2i_r1"]
                )
            )
    return results


def main() -> None:
    import pyarrow.parquet as pq

    from fast_eg2_mlx import FastEmbeddingGemma2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="intro/flickr8k test split")
    parser.add_argument(
        "--tokens", nargs="+", type=int, default=[70, 140, 100, 49, 280]
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--train-csv",
        type=Path,
        help="Optional independent caption bank from train/metadata.csv",
    )
    args = parser.parse_args()
    rows = pq.read_table(args.parquet).to_pylist()
    paths = [row["image"]["bytes"] for row in rows]
    captions = [row[f"caption_{i}"] for row in rows for i in range(CAPTIONS)]
    runner = FastEmbeddingGemma2()
    text = runner.encode_texts(captions, prompt_name="SearchQuery", batch_size=64)
    vectors = {}
    rates = {}
    for tokens in dict.fromkeys([*args.tokens, 280]):
        start = perf_counter()
        vectors[tokens] = runner.encode_images(
            paths, max_soft_tokens=tokens, batch_size=args.batch_size
        )
        rates[tokens] = round(len(rows) / (perf_counter() - start), 2)
    bank = None
    if args.train_csv:
        with args.train_csv.open(encoding="utf-8", newline="") as stream:
            training_queries = [row["caption_0"] for row in csv.DictReader(stream)]
        bank = runner.encode_texts(
            training_queries, prompt_name="SearchQuery", batch_size=64
        )
    print(
        json.dumps(
            {
                "images": len(rows),
                "batch_size": args.batch_size,
                "images_per_second": rates,
                "results": report(vectors, text, bank),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
