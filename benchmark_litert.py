"""Measure LiteRT-LM image throughput against a fixed Flickr8k text gallery."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_retrieval import CAPTIONS, recall_hits


def validate(vectors, count):
    if vectors.shape != (count, 768) or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1, atol=1e-3
    ):
        raise ValueError(f"Expected {count} normalized 768-dimensional vectors")


def encode(engine, inputs, batch_size, options):
    batches = []
    start = perf_counter()
    for i in range(0, len(inputs), batch_size):
        batch = engine.compute_embedding_batch(inputs[i : i + batch_size], options)
        batches.append(np.asarray([x.embedding for x in batch], dtype=np.float32))
    vectors = np.concatenate(batches)
    seconds = perf_counter() - start
    validate(vectors, len(inputs))
    return vectors, seconds


def run_litert(args, images):
    import litert_lm as lm

    backend = getattr(lm.Backend, args.backend)()
    inputs = [lm.Content.ImageBytes(image) for image in images]
    # The CoreAI package has a 140-token signature. A smaller budget is
    # a preprocessing limit within this signature, not a smaller graph.
    options = lm.EmbeddingOptions(
        vision_tokens_per_image=None if args.tokens == 140 else args.tokens
    )
    start = perf_counter()
    with lm.EmbeddingEngine(
        str(args.model.resolve()),
        backend=backend,
        vision_tokens_per_image=140,
        min_vision_tokens_per_image=140,
    ) as engine:
        load_time = perf_counter() - start
        _, first = encode(engine, inputs[:1], 1, options)
        vectors, seconds = encode(engine, inputs, args.batch_size, options)
    return vectors, seconds, load_time, first


def run_mlx(args, images, rows):
    from fast_eg2_mlx import FastEmbeddingGemma2

    start = perf_counter()
    runner = FastEmbeddingGemma2()
    load_time = perf_counter() - start
    captions = [row[f"caption_{i}"] for row in rows for i in range(CAPTIONS)]
    text = runner.encode_texts(captions, prompt_name="SearchQuery", batch_size=64)
    validate(text, len(captions))
    np.save(args.text, text)
    start = perf_counter()
    runner.encode_images(images[:1], max_soft_tokens=args.tokens, batch_size=1)
    first = perf_counter() - start
    start = perf_counter()
    vectors = runner.encode_images(
        images, max_soft_tokens=args.tokens, batch_size=args.batch_size, num_workers=8
    )
    seconds = perf_counter() - start
    validate(vectors, len(images))
    return vectors, seconds, load_time, first, text


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", nargs="?", type=Path, help="LiteRT-LM file for NPU or GPU"
    )
    parser.add_argument("test", type=Path)
    parser.add_argument(
        "text", type=Path, help="MLX writes this .npy gallery, LiteRT reads it"
    )
    parser.add_argument("--backend", choices=["NPU", "GPU", "MLX"], required=True)
    parser.add_argument("--tokens", type=int, choices=[100, 140], default=140)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.text.suffix != ".npy":
        parser.error("Use a positive batch size and a .npy text path")
    if (args.backend == "MLX") != (args.model is None):
        parser.error("Pass a LiteRT model before the test file for NPU and GPU only")
    if args.save and args.save.suffix != ".npy":
        parser.error("Use a .npy image vector path")
    if args.save and args.save.resolve() == args.text.resolve():
        parser.error("Use distinct text and image vector paths")
    rows = pq.read_table(args.test).to_pylist()
    if len(rows) != 1000 or {row["split"] for row in rows} != {"test"}:
        parser.error("Expected the full Flickr8k test split")
    images = [row["image"]["bytes"] for row in rows]
    if args.backend == "MLX":
        vectors, seconds, load_time, first, text = run_mlx(args, images, rows)
    else:
        text = np.load(args.text)
        validate(text, len(images) * CAPTIONS)
        vectors, seconds, load_time, first = run_litert(args, images)
    if args.save:
        np.save(args.save, vectors)
    hits = recall_hits(vectors @ text.T)
    report = {
        "backend": args.backend,
        "tokens": args.tokens,
        "batch_size": args.batch_size,
        "images": len(images),
        "captions": len(text),
        "engine_load_seconds": load_time,
        "first_image_seconds": first,
        "seconds": seconds,
        "images_per_second": len(images) / seconds,
        "recall_pct": {k: round(float(v.mean() * 100), 3) for k, v in hits.items()},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
