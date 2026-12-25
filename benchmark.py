"""Reproducible fidelity, throughput, and peak-memory benchmark for FastEmbeddingGemma2."""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_vlm.embedding_loader import load_embedding_model
from mlx_vlm.utils import get_model_path, load_config, load_processor
from PIL import Image

from fast_eg2_mlx import FastEmbeddingGemma2, open_image_rgb


@dataclass(frozen=True)
class BenchSpec:
    repo: str
    msts: list[int]
    batch_sizes: list[int]
    compile_forward: bool = True
    use_fast_rms_norm: bool = True
    e2e: bool = False


def cos_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float | bool]:
    if a.shape != b.shape:
        raise ValueError(f"cos_stats shape mismatch: {a.shape} vs {b.shape}")
    c = np.sum(a * b, axis=-1)
    diff = np.abs(a - b).max(axis=-1)
    return {
        "min_cos": float(c.min()),
        "mean_cos": float(c.mean()),
        "p05_cos": float(np.percentile(c, 5)),
        "max_abs_diff": float(diff.max()),
        "has_nan": bool(np.isnan(a).any() or np.isnan(b).any()),
    }


def make_synthetic_images(
    n: int, width: int = 1024, height: int = 768
) -> list[Image.Image]:
    rng = np.random.default_rng(42)
    imgs: list[Image.Image] = []
    for _ in range(n):
        arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        imgs.append(Image.fromarray(arr, mode="RGB"))
    return imgs


def load_test_images(images_dir: Path | None, count: int) -> list[Image.Image]:
    if images_dir is None:
        return make_synthetic_images(count)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in exts)[:count]
    if not paths:
        raise FileNotFoundError(f"No images found under {images_dir}")
    return [open_image_rgb(p) for p in paths]


def _prepare_stock_inputs(
    processor: Any,
    batch_imgs: list[Image.Image],
    mst: int,
) -> dict[str, Any]:
    inputs = processor(
        images=[[im] for im in batch_imgs],
        padding=True,
        max_soft_tokens=mst,
        return_tensors="mlx",
    )
    if int(inputs["input_ids"].shape[0]) != len(batch_imgs):
        raise RuntimeError(
            f"Expected batch size {len(batch_imgs)}, got input_ids shape {inputs['input_ids'].shape}"
        )
    n_patches = int(inputs["pixel_values"].shape[1])
    if n_patches > mst * 9:
        raise RuntimeError(
            f"Stock processor ignored max_soft_tokens={mst}: got {n_patches} patches (> {mst * 9})"
        )
    return inputs


def _eval_stock_inputs(model: Any, inputs: dict[str, Any]) -> np.ndarray:
    out = model(**inputs).text_embeds
    mx.eval(out)
    return np.asarray(out, dtype=np.float32)


def bench_stock_mlx(
    images: list[Image.Image],
    repo: str,
    msts: list[int],
    batch_sizes: list[int],
    *,
    e2e: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    model_path = get_model_path(repo)
    cfg = dict(load_config(model_path))
    cfg["audio_config"] = None
    model = load_embedding_model(model_path, config=cfg)
    processor = load_processor(model_path)
    mx.eval(model.parameters())

    ref_embs = _eval_stock_inputs(
        model, _prepare_stock_inputs(processor, images[:16], 280)
    )
    homog = images[0]
    perf: dict[str, Any] = {}
    for mst in msts:
        perf[f"mst_{mst}"] = {}
        for bs in batch_sizes:
            batch_imgs = [homog] * bs
            iters = 3
            if e2e:
                _eval_stock_inputs(
                    model, _prepare_stock_inputs(processor, batch_imgs, mst)
                )
                mx.reset_peak_memory()
                t0 = time.perf_counter()
                for _ in range(iters):
                    _eval_stock_inputs(
                        model, _prepare_stock_inputs(processor, batch_imgs, mst)
                    )
                dt = (time.perf_counter() - t0) / iters
            else:
                inputs = _prepare_stock_inputs(processor, batch_imgs, mst)
                _eval_stock_inputs(model, inputs)
                mx.reset_peak_memory()
                t0 = time.perf_counter()
                for _ in range(iters):
                    _eval_stock_inputs(model, inputs)
                dt = (time.perf_counter() - t0) / iters
            perf[f"mst_{mst}"][str(bs)] = {
                "img_per_sec": round(bs / dt, 2),
                "ms_per_img": round(1000.0 * dt / bs, 2),
                "peak_gb": round(mx.get_peak_memory() / 1e9, 3),
                "timing_mode": "e2e" if e2e else "gpu_forward_only",
            }

    del model, processor
    gc.collect()
    mx.clear_cache()
    return ref_embs, perf


def bench_fast_mlx(
    images: list[Image.Image],
    ref_embs: np.ndarray,
    spec: BenchSpec,
) -> dict[str, Any]:
    runner = FastEmbeddingGemma2(
        spec.repo,
        compile_forward=spec.compile_forward,
        use_fast_rms_norm=spec.use_fast_rms_norm,
    )
    active_gb = round(mx.get_active_memory() / 1e9, 3)
    fast_embs = runner.encode_images(
        images[:16], max_soft_tokens=280, batch_size=8, pre_decoded=True
    )
    fidelity = cos_stats(fast_embs, ref_embs)

    homog = images[0]
    perf: dict[str, Any] = {}
    for mst in spec.msts:
        arr0, (th, tw) = runner.resize_for_budget(homog, mst)
        p_h, p_w = th // runner.patch_size, tw // runner.patch_size
        prefix_key, suffix_key = runner._build_image_delimiters(None, None)
        fwd = runner._get_image_forward(p_h, p_w, prefix_key, suffix_key)
        perf[f"mst_{mst}"] = {}
        for bs in spec.batch_sizes:
            if spec.e2e:
                batch_imgs = [homog] * bs
                runner.encode_images(
                    batch_imgs,
                    max_soft_tokens=mst,
                    batch_size=bs,
                    pre_decoded=True,
                )
                mx.reset_peak_memory()
                t0 = time.perf_counter()
                iters = 3
                for _ in range(iters):
                    runner.encode_images(
                        batch_imgs,
                        max_soft_tokens=mst,
                        batch_size=bs,
                        pre_decoded=True,
                    )
                dt = (time.perf_counter() - t0) / iters
            else:
                batch_arr = np.repeat(arr0[None, ...], bs, axis=0)
                mx.eval(fwd(mx.array(batch_arr)))
                mx.reset_peak_memory()
                t0 = time.perf_counter()
                iters = 5
                for _ in range(iters):
                    mx.eval(fwd(mx.array(batch_arr)))
                dt = (time.perf_counter() - t0) / iters
            perf[f"mst_{mst}"][str(bs)] = {
                "img_per_sec": round(bs / dt, 2),
                "ms_per_img": round(1000.0 * dt / bs, 2),
                "peak_gb": round(mx.get_peak_memory() / 1e9, 3),
                "resized_hw": [th, tw],
                "n_patches": p_h * p_w,
                "n_soft_tokens": (p_h // runner.pool_k) * (p_w // runner.pool_k),
                "timing_mode": "e2e" if spec.e2e else "gpu_forward_only",
            }

    del runner
    gc.collect()
    mx.clear_cache()
    return {
        "repo": spec.repo,
        "active_model_gb": active_gb,
        "fidelity_vs_stock_mlx_bf16": fidelity,
        "perf": perf,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark FastEmbeddingGemma2 on MLX."
    )
    parser.add_argument(
        "--images-dir", type=Path, default=None, help="Directory of test images."
    )
    parser.add_argument("--repo", default="mlx-community/embeddinggemma-2-bf16")
    parser.add_argument(
        "--msts", default="70,140,280", help="Comma-separated max_soft_tokens."
    )
    parser.add_argument(
        "--batch-sizes", default="1,4,8,16,32", help="Comma-separated batch sizes."
    )
    parser.add_argument(
        "--e2e",
        action="store_true",
        help="Time full CPU resize + GPU forward for both runners (default: GPU forward only).",
    )
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    msts = [int(x) for x in args.msts.split(",") if x.strip()]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    images = load_test_images(args.images_dir, count=max(16, max(batch_sizes)))

    ref_embs, stock_perf = bench_stock_mlx(
        images,
        "mlx-community/embeddinggemma-2-bf16",
        [m for m in msts if m in (70, 140, 280)],
        batch_sizes,
        e2e=args.e2e,
    )
    spec = BenchSpec(repo=args.repo, msts=msts, batch_sizes=batch_sizes, e2e=args.e2e)
    fast_res = bench_fast_mlx(images, ref_embs, spec)
    report = {"stock_mlx_vlm_bf16": stock_perf, "fast_mlx": fast_res}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
