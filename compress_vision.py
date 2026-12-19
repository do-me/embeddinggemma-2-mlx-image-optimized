"""Experimental structured pruning for the 100-token reconstructed model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np

from fast_eg2_mlx import FastEmbeddingGemma2
from vision_ops import _stream_batches, open_image_rgb, vision_hidden_states

SELECTOR = Path(__file__).parent / "selectors/flickr8k-reconstructed.safetensors"


# Each entry specifies whole attention heads and gated MLP channels removed.
PLANS = {
    "early": [(0, 768)] * 6 + [(0, 0)] * 10,
    "front": [(0, 1024)] * 6 + [(0, 0)] * 10,
    "heads": [(2, 0)] * 4 + [(0, 0)] * 12,
    "tapered": [(0, 512)] * 6 + [(0, 128)] * 10,
    "hybrid": [(2, 1024)] * 3 + [(0, 1024)] * 3 + [(0, 0)] * 9 + [(0, 768)],
    "uniform": [(0, 512)] * 16,
}


def training_slice(path, count=384):
    import pyarrow.parquet as pq

    table = pq.ParquetFile(path)
    batch = next(table.iter_batches(batch_size=count, columns=["image", "split"]), None)
    rows = [] if batch is None else batch.to_pylist()
    if len(rows) != count or any(row["split"] != "train" for row in rows):
        raise ValueError(f"Expected {count} images from the training split")
    return [row["image"]["bytes"] for row in rows]


def reconstructed():
    return FastEmbeddingGemma2(
        fast_patch_limit=576, reduction_layer=1, patch_selector=SELECTOR
    )


def gram_function(runner, grid):
    geom = runner._get_vision_geom(*grid)

    def forward(x):
        return vision_hidden_states(
            runner.model, x, grid, geom, runner.vision_arch, collect_grams=True
        )[2]

    return mx.compile(forward)


def collect_grams(runner, images, make_function=gram_function):
    """Sum per-batch statistics with a compiled function per image grid."""
    cache = {}
    total = None

    def prepare(image):
        return runner.resize_for_budget(open_image_rgb(image), 100)

    with ThreadPoolExecutor(8) as pool:
        for batch in _stream_batches(pool, prepare, images, 16, 8):
            x = mx.array(np.stack([arr for _, arr in batch]))
            grid = tuple(size // runner.patch_size for size in x.shape[1:3])
            if grid not in cache:
                cache[grid] = make_function(runner, grid)
            obs = cache[grid](x)
            if total is None:
                total = obs
            else:
                total = tuple(a + b for a, b in zip(total, obs, strict=True))
            mx.eval(total)
    if total is None:
        raise ValueError("Empty training split")
    return total


def removal_order(precision, weights, group):
    """Rank individual channels or whole heads by estimated reconstruction cost."""
    if group == 1:
        return np.argsort((weights * weights).sum(1) / precision.diagonal())
    cost = []
    for start in range(0, len(weights), group):
        sl = slice(start, start + group)
        block = weights[sl]
        cost.append(np.sum(block * np.linalg.solve(precision[sl, sl], block)))
    return (np.argsort(cost)[:, None] * group + np.arange(group)).flatten()


def refit(gram, weight, drop, group=1):
    """Minimize ridge-regularized output error using a block inverse update."""
    w = np.asarray(weight, dtype=np.float64).T
    if group <= 0 or len(w) % group or not 0 < drop * group < len(w):
        raise ValueError("Remove whole groups and leave at least one group")
    g = np.asarray(gram, dtype=np.float64)
    scale = np.sqrt(np.maximum(g.diagonal(), 1e-10))
    correlation = g / scale[:, None] / scale[None, :]
    normalized = w * scale[:, None]
    precision = np.linalg.inv(correlation + 0.01 * np.eye(len(w)))
    order = removal_order(precision, normalized, group)
    cut = drop * group
    removed, kept = np.sort(order[:cut]), np.sort(order[cut:])
    factor = np.linalg.solve(precision[np.ix_(removed, removed)], normalized[removed])
    update = -precision[np.ix_(kept, removed)] @ factor
    result = (normalized[kept] + update) / scale[kept, None]
    return kept.astype(np.int32), result.T.astype(np.float32)


def fit_width(runner, grams, plan):
    """Fit (heads, MLP channels) removal counts without modifying the source model."""
    layers = runner.model.vision_tower.encoder.layers
    if len(plan) != len(layers) or len(grams) != 2 * len(layers):
        raise ValueError("Expected a plan and two Gram matrices per block")
    state = {}
    for i, (layer, (heads, channels)) in enumerate(zip(layers, plan, strict=True)):
        for name, count, proj, gram, group in (
            (
                "attention",
                heads,
                layer.self_attn.o_proj,
                grams[2 * i],
                runner.vis_head_dim,
            ),
            ("mlp", channels, layer.mlp.down_proj, grams[2 * i + 1], 1),
        ):
            if count:
                weight = np.asarray(proj.linear.weight.astype(mx.float32))
                ids, fitted = refit(gram, weight, count, group)
                state[f"{i}.{name}.ids"] = mx.array(ids)
                state[f"{i}.{name}.weight"] = mx.array(fitted).astype(mx.bfloat16)
    mx.eval(state)
    return state


def check_projection(ids, weight, shape, group):
    """Require ordered, complete groups before indexing the packed QKV matrix."""
    rows, width = shape
    if (
        ids.ndim != 1
        or ids.dtype != mx.int32
        or not 0 < ids.size < width
        or ids.size % group
        or weight.shape != (rows, ids.size)
        or weight.dtype != mx.bfloat16
    ):
        raise ValueError("Invalid pruned projection dimensions or dtype")
    positions = np.asarray(ids)
    if (
        positions[0] < 0
        or positions[-1] >= width
        or np.any(np.diff(positions) <= 0)
        or np.any(positions.reshape(-1, group) % group != np.arange(group))
    ):
        raise ValueError("Invalid channel indices or partial attention heads")
    if not mx.all(mx.isfinite(weight)).item():
        raise ValueError("Nonfinite projection weights")


def apply_width(runner, state):
    """Install fitted projections into a fresh reconstructed model."""
    arch = runner.vision_arch
    qkv = list(arch.packed_qkv)
    layers = runner.model.vision_tower.encoder.layers
    pending = dict(state)
    if not pending or len(qkv) != len(layers):
        raise ValueError("Expected fitted projections and packed BF16 vision weights")
    for i, layer in enumerate(layers):
        for name, proj, group in (
            ("attention", layer.self_attn.o_proj, arch.vis_head_dim),
            ("mlp", layer.mlp.down_proj, 1),
        ):
            key = f"{i}.{name}"
            if f"{key}.ids" not in pending:
                continue
            ids = pending.pop(f"{key}.ids")
            weight = pending.pop(f"{key}.weight", None)
            if weight is None:
                raise ValueError(f"Missing projection {key}")
            check_projection(ids, weight, proj.linear.weight.shape, group)
            proj.linear.weight = weight
            if name == "attention":
                width = arch.vis_hidden
                qkv[i] = qkv[i].reshape(3, -1, width)[:, ids].reshape(-1, width)
            else:
                for branch in (layer.mlp.gate_proj, layer.mlp.up_proj):
                    branch.linear.weight = branch.linear.weight[ids]
    if pending:
        raise ValueError(f"Unknown projection tensors {sorted(pending)}")
    runner.vision_arch = replace(arch, packed_qkv=tuple(qkv))
    runner._compiled_image_fns.clear()
    mx.eval(runner.model.parameters(), qkv)
    return runner


def load_compressed(path: str | Path) -> FastEmbeddingGemma2:
    """Load a width checkpoint produced by benchmark_width.py from this checkout."""
    return apply_width(reconstructed(), mx.load(str(path), format="safetensors"))


def load_bridge(
    width_path: str | Path | None = None,
    *,
    patch_limit: int = 576,
    magnitude_aware: bool = False,
) -> FastEmbeddingGemma2:
    """Combine the learned third-block residual with optional fitted widths."""
    runner = FastEmbeddingGemma2(
        fast_patch_limit=patch_limit,
        reduction_layer=1,
        patch_selector=SELECTOR.with_name("flickr8k-bridge.safetensors"),
    )
    if magnitude_aware:
        arch = runner.vision_arch
        runner.vision_arch = replace(
            arch, selector=replace(arch.selector, magnitude_aware=True)
        )
    if width_path is None:
        return runner
    state = mx.load(str(width_path), format="safetensors")
    # Block 3 is a single learned residual. Its original projections are unused.
    return apply_width(
        runner, {k: v for k, v in state.items() if not k.startswith("2.")}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--plan", choices=PLANS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images = training_slice(args.train)
    runner = reconstructed()
    state = fit_width(runner, collect_grams(runner, images), PLANS[args.plan])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    mx.save_safetensors(str(args.output), state)


if __name__ == "__main__":
    main()
