"""Measure warm path-to-embedding throughput and cosine versus unfused BF16."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmark import cos_stats
from fast_eg2_mlx import FastEmbeddingGemma2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=[70, 100, 140, 280])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    paths = (
        sorted(
            p
            for p in args.directory.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and p.is_file()
        )
        * args.repeat
    )
    if not paths:
        parser.error("No input images. Check the directory and repeat count.")
    options = {"batch_size": args.batch_size, "num_workers": args.workers}
    reference = FastEmbeddingGemma2(fuse_vision=False)
    target = reference.encode_images(paths, max_soft_tokens=280, **options)
    runner = FastEmbeddingGemma2()
    for tokens in args.tokens:
        baseline = (
            target
            if tokens == 280
            else reference.encode_images(paths, max_soft_tokens=tokens, **options)
        )
        runner.encode_images(paths, max_soft_tokens=tokens, **options)
        rates = []
        for _ in range(3):
            start = perf_counter()
            result = runner.encode_images(paths, max_soft_tokens=tokens, **options)
            rates.append(round(len(paths) / (perf_counter() - start), 3))
        print(
            json.dumps(
                {
                    "images": len(paths),
                    "budget": tokens,
                    **options,
                    "fused": bool(runner.vision_arch.packed_qkv),
                    "images_per_second": rates,
                    "median": median(rates),
                    "vs_same_budget": cos_stats(result, baseline),
                    "vs_280": cos_stats(result, target),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
