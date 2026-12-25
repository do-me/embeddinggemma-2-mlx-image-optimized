"""Vision geometry cache, 2D axial RoPE, forward-pass kernels, and post-processing."""

from __future__ import annotations

import io
import tarfile
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_vlm.models.pooling import normalize_embeddings
from PIL import Image, ImageFile

from adaptive_vision import PatchSelector, attention_bias, patch_routes
from fused_vision import packed_heads
from metal_ops import gated_gelu, restore_pool, text_block

ImageFile.LOAD_TRUNCATED_IMAGES = True


@dataclass(frozen=True)
class VisionArch:
    patch_size: int
    pool_k: int
    vis_hidden: int
    vis_heads: int
    vis_head_dim: int
    vis_root_hidden: float
    dtype: mx.Dtype
    use_fast_rms_norm: bool = True
    packed_qkv: tuple[mx.array, ...] = ()
    patch_reduction: float = 0.0
    reduction_layer: int = 2
    fast_patch_limit: int | None = None
    selector: PatchSelector | None = None


def rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def build_vision_bucket_cache(
    p_h: int,
    p_w: int,
    pos_table: mx.array,
    head_dim: int,
    rope_theta: float,
    dtype: mx.Dtype,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Precompute 2D positional embeddings and axial RoPE cos/sin for a (p_h, p_w) grid."""
    gx, gy = np.meshgrid(
        np.arange(p_w, dtype=np.int32),
        np.arange(p_h, dtype=np.int32),
        indexing="xy",
    )
    pos_x = mx.array(gx.reshape(-1))
    pos_y = mx.array(gy.reshape(-1))
    pos_emb = (pos_table[0, pos_x] + pos_table[1, pos_y]).astype(dtype)[None, :, :]

    channels_per_dim = 2 * (head_dim // 4)
    half_per_dim = channels_per_dim // 2
    freq_exp = (2.0 / channels_per_dim) * mx.arange(0, half_per_dim, dtype=mx.float32)
    timescale = mx.power(mx.array(rope_theta, dtype=mx.float32), freq_exp)

    def _cos_sin(pos_1d: mx.array) -> tuple[mx.array, mx.array]:
        ang = pos_1d[:, None].astype(mx.float32) / timescale[None, :]
        c = mx.concatenate([mx.cos(ang), mx.cos(ang)], axis=-1).astype(dtype)
        s = mx.concatenate([mx.sin(ang), mx.sin(ang)], axis=-1).astype(dtype)
        return c[None, :, None, :], s[None, :, None, :]

    cos_x, sin_x = _cos_sin(pos_x)
    cos_y, sin_y = _cos_sin(pos_y)
    mx.eval(pos_emb, cos_x, sin_x, cos_y, sin_y)
    return pos_emb, cos_x, sin_x, cos_y, sin_y


def apply_cached_2d_rope(
    x: mx.array,
    cos_x: mx.array,
    sin_x: mx.array,
    cos_y: mx.array,
    sin_y: mx.array,
) -> mx.array:
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    y0 = x0 * cos_x + rotate_half(x0) * sin_x
    y1 = x1 * cos_y + rotate_half(x1) * sin_y
    return mx.concatenate([y0, y1], axis=-1)


def _vision_norm(x: mx.array, norm_mod: nn.Module, use_fast: bool) -> mx.array:
    if not use_fast:
        return norm_mod(x)
    w = getattr(norm_mod, "weight", None)
    if w is not None and w.dtype != x.dtype:
        w = w.astype(x.dtype)
    return mx.fast.rms_norm(x, w, norm_mod.eps)


def _reference_heads(
    x: mx.array, attn: nn.Module, angles: tuple[mx.array, ...], arch: VisionArch
) -> tuple[mx.array, mx.array, mx.array]:
    shape = (*x.shape[:2], arch.vis_heads, arch.vis_head_dim)
    cos_x, sin_x, cos_y, sin_y = angles
    q = attn.q_proj(x).reshape(*shape)
    k_t = attn.k_proj(x).reshape(*shape)
    v = attn.v_proj(x).reshape(*shape)

    q = _vision_norm(q, attn.q_norm, arch.use_fast_rms_norm)
    k_t = _vision_norm(k_t, attn.k_norm, arch.use_fast_rms_norm)
    v = _vision_norm(v, attn._v_norm, arch.use_fast_rms_norm)

    q = apply_cached_2d_rope(q, cos_x, sin_x, cos_y, sin_y).transpose(0, 2, 1, 3)
    k_t = apply_cached_2d_rope(k_t, cos_x, sin_x, cos_y, sin_y).transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)

    return q, k_t, v


def _gram(x: mx.array) -> mx.array:
    flat = x.reshape(-1, x.shape[-1]).astype(mx.float32)
    return flat.T @ flat


def vision_hidden_states(
    model: Any,
    pixels_u8: mx.array,
    grid_hw: tuple[int, int],
    geom: tuple[mx.array, ...],
    arch: VisionArch,
    *,
    capture: tuple[int, ...] = (),
    collect_grams: bool = False,
) -> tuple[mx.array, mx.array | None, tuple[mx.array, ...]]:
    """Capture 1-based block outputs or alternating attention and MLP input Grams."""
    state = vision_input(model, pixels_u8, grid_hw, geom, arch)
    final, states = vision_layers(
        model, state, grid_hw, arch, capture=capture, collect_grams=collect_grams
    )
    return final.h, final.restore, states


@dataclass(frozen=True)
class VisionState:
    h: mx.array
    angles: tuple[mx.array, ...]
    restore: mx.array | None = None
    bias: mx.array | None = None


def vision_input(model, pixels_u8, grid_hw, geom, arch) -> VisionState:
    p_h, p_w = grid_hw
    pos_emb = geom[0]
    batch_sz = pixels_u8.shape[0]
    p = arch.patch_size

    patches = pixels_u8.reshape(batch_sz, p_h, p, p_w, p, 3).transpose(0, 1, 3, 2, 4, 5)
    patches = patches.reshape(batch_sz, p_h * p_w, p * p * 3).astype(arch.dtype)
    patches = patches * mx.array(2.0 / 255.0, dtype=arch.dtype) - mx.array(
        1.0, dtype=arch.dtype
    )
    h = model.vision_tower.patch_embedder.input_proj(patches) + pos_emb

    return VisionState(h, geom[1:])


def vision_layers(
    model,
    state: VisionState,
    grid_hw,
    arch: VisionArch,
    *,
    start: int = 0,
    stop_before_mlp: int | None = None,
    capture: tuple[int, ...] = (),
    collect_grams: bool = False,
) -> tuple[VisionState, tuple[mx.array, ...]]:
    """Resume at a block boundary and optionally pause after its attention residual."""
    residual = arch.selector.weights.get("block3_residual") if arch.selector else None
    if collect_grams and residual is not None:
        raise ValueError("Cannot fit widths on a replaced block")
    if collect_grams and (capture or arch.fast_patch_limit is None):
        raise ValueError("Gram collection requires the fast path without state capture")
    h, angles, restore, bias = state.h, state.angles, state.restore, state.bias
    p_h, p_w = grid_hw
    batch_sz = h.shape[0]
    states = []
    fraction = arch.patch_reduction
    if arch.fast_patch_limit is not None:
        fraction = min(0.5, max(0.0, 1.0 - arch.fast_patch_limit / (p_h * p_w)))
    layers = model.vision_tower.encoder.layers
    for index in range(start, len(layers)):
        layer = layers[index]
        if fraction and index == arch.reduction_layer:
            chosen, restore = patch_routes(
                h,
                p_w,
                fraction,
                preserve_center=arch.fast_patch_limit is not None,
                selector=arch.selector,
            )
            h = mx.take_along_axis(h, chosen[..., None], axis=1)
            angles = tuple(t[0, chosen] for t in angles)
            bias = attention_bias(restore, h.shape[1], h.dtype)

        if index == 2 and residual is not None:
            h = h + mx.fast.rms_norm(h, None, 1e-6) @ residual
            if index + 1 in capture:
                states.append(h)
            continue

        normed = layer.input_layernorm(h)
        attn = layer.self_attn
        if arch.packed_qkv:
            packed = arch.packed_qkv[index]
            heads = packed.shape[0] // (3 * arch.vis_head_dim)
            q, k_t, v = packed_heads(normed, packed, attn, angles, heads)
        else:
            q, k_t, v = _reference_heads(normed, attn, angles, arch)

        attn_out = mx.fast.scaled_dot_product_attention(q, k_t, v, scale=1.0, mask=bias)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch_sz, h.shape[1], -1)
        if collect_grams:
            states.append(_gram(attn_out))
        attn_out = attn.o_proj(attn_out)
        h = h + layer.post_attention_layernorm(attn_out)

        if index == stop_before_mlp:
            break
        features = layer.pre_feedforward_layernorm(h)
        if arch.fast_patch_limit is None:
            ffw = layer.mlp(features)
        else:
            mlp = layer.mlp
            hidden = gated_gelu(mlp.gate_proj(features), mlp.up_proj(features))
            if collect_grams:
                states.append(_gram(hidden))
            ffw = mlp.down_proj(hidden)
        h = h + layer.post_feedforward_layernorm(ffw)

        if index + 1 in capture:
            states.append(h)
    return VisionState(h, angles, restore, bias), tuple(states)


def vision_forward_unpadded(
    model: Any,
    pixels_u8: mx.array,
    grid_hw: tuple[int, int],
    geom: tuple[mx.array, ...],
    arch: VisionArch,
) -> mx.array:
    """Unpadded Gemma4 vision encoder + exact 3x3 reshape pooling + vision projection."""
    h, restore, _ = vision_hidden_states(model, pixels_u8, grid_hw, geom, arch)
    return pool_vision(model, h, restore, grid_hw, arch)


def pool_vision(model, h, restore, grid_hw, arch):
    p_h, p_w = grid_hw
    batch_sz = h.shape[0]
    k = arch.pool_k
    if restore is not None and arch.fast_patch_limit is not None:
        pooled = restore_pool(h, restore, p_w)
    else:
        if restore is not None:
            h = mx.take_along_axis(h, restore[..., None], axis=1)
        n_soft = (p_h // k) * (p_w // k)
        pooled = (
            h.reshape(batch_sz, p_h // k, k, p_w // k, k, arch.vis_hidden)
            .astype(mx.float32)
            .mean(axis=(2, 4))
            .reshape(batch_sz, n_soft, arch.vis_hidden)
            .astype(arch.dtype)
        )
    pooled = pooled * mx.array(arch.vis_root_hidden, dtype=arch.dtype)
    return model.embed_vision(pooled)


def image_text_stage(runner, p_h, p_w, prefix_ids, suffix_ids):
    """Share delimiter handling and language projection across image pipelines."""
    pre_emb = runner._embed_token_ids(prefix_ids)
    suf_emb = runner._embed_token_ids(suffix_ids)
    n_soft = (p_h // runner.pool_k) * (p_w // runner.pool_k)
    sliding_mask = runner._get_sliding_mask(
        pre_emb.shape[1] + n_soft + suf_emb.shape[1]
    )

    def finish(vis_emb):
        batch_sz = vis_emb.shape[0]
        pre = mx.broadcast_to(pre_emb, (batch_sz, pre_emb.shape[1], pre_emb.shape[2]))
        suf = mx.broadcast_to(suf_emb, (batch_sz, suf_emb.shape[1], suf_emb.shape[2]))
        seq = mx.concatenate([pre, vis_emb, suf], axis=1)
        return language_forward_unpadded(
            runner.model.language_model, seq, sliding_mask, runner._text_weights
        )

    return finish


def language_forward_unpadded(
    lm: Any,
    inputs_embeds: mx.array,
    sliding_mask: mx.array | None,
    packed_weights: tuple[mx.array, ...] = (),
) -> mx.array:
    """Unpadded 24-layer bidirectional TextModel + mean pooling + L2 normalization."""
    seq_len = inputs_embeds.shape[1]
    position_ids = mx.arange(seq_len)[None]
    per_layer_inputs = lm.ple(inputs_embeds) if lm.ple is not None else None
    h = inputs_embeds
    for i, layer in enumerate(lm.layers):
        mask = sliding_mask if lm.config.layer_types[i] == "sliding_attention" else None
        pli = None if per_layer_inputs is None else per_layer_inputs[:, :, i]
        if packed_weights:
            h = text_block(h, layer, packed_weights[i], mask, position_ids, pli)
        else:
            h = layer(h, mask, position_ids, pli)
    projected = lm.embedding_projection(lm.norm(h))
    pooled = mx.mean(projected.astype(mx.float32), axis=1)
    return normalize_embeddings(pooled)


def open_image_rgb(src: Any) -> Image.Image:
    """Open PIL.Image, filesystem path, or raw image bytes as an RGB PIL.Image."""
    if isinstance(src, Image.Image):
        return src.convert("RGB") if src.mode != "RGB" else src
    if isinstance(src, (bytes, bytearray)):
        with Image.open(io.BytesIO(src)) as im:
            return im.convert("RGB")
    if isinstance(src, (str, Path)):
        with Image.open(src) as im:
            return im.convert("RGB")
    raise TypeError(f"Unsupported image source type: {type(src)}")


def truncate_and_normalize(embs: np.ndarray, dim: int | None) -> np.ndarray:
    """Apply Matryoshka truncation and L2 re-normalization in float32."""
    arr = embs.astype(np.float32, copy=False)
    if dim is not None and dim < arr.shape[1]:
        arr = arr[:, :dim].copy()
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-9)


def row_zscore_similarity(
    image_embs: np.ndarray,
    text_embs: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Row-wise z-scored cosine similarity matrix to remove per-image hubness offsets."""
    sim = image_embs.astype(np.float32) @ text_embs.astype(np.float32).T
    mean = sim.mean(axis=1, keepdims=True)
    std = sim.std(axis=1, keepdims=True)
    return (sim - mean) / np.maximum(std, eps)


def read_tar_members_grouped(
    rows: Sequence[tuple[int, str, str]],
    data_root: Path,
) -> list[tuple[int, bytes]]:
    """Read members grouped by tar archive to avoid repeated archive opens."""
    by_tar: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for idx, rel_tar, member in rows:
        by_tar[rel_tar].append((idx, member))

    results: list[tuple[int, bytes]] = []
    for rel_tar, items in by_tar.items():
        tar_path = data_root / rel_tar
        wanted: dict[str, list[int]] = defaultdict(list)
        for idx, member in items:
            wanted[member].append(idx)
        with tarfile.open(tar_path, "r") as tf:
            for m_name, indices in wanted.items():
                fobj = tf.extractfile(m_name)
                if fobj is not None:
                    with fobj:
                        data = fobj.read()
                    for idx in indices:
                        results.append((idx, data))
    return results


def _stream_batches(
    pool: ThreadPoolExecutor,
    prepare: Callable[[Any], tuple[np.ndarray, tuple[int, int]]],
    sources: Sequence[Any],
    batch_size: int,
    workers: int,
) -> Iterator[list[tuple[int, np.ndarray]]]:
    """Yield full buckets immediately and bound the queue of decoded images."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    def decoded() -> Iterator[tuple[np.ndarray, tuple[int, int]]]:
        depth = max(2 * batch_size, 2 * workers)
        queue = deque()
        for source in sources:
            queue.append(pool.submit(prepare, source))
            if len(queue) == depth:
                yield queue.popleft().result()
        for future in queue:
            yield future.result()

    buckets: dict[tuple[int, int], list[tuple[int, np.ndarray]]] = defaultdict(list)
    # Flush rare shapes periodically to cap memory even for panorama-heavy inputs.
    window = max(1024, 32 * batch_size)
    for i, (arr, hw) in enumerate(decoded()):
        buckets[hw].append((i, arr))
        if len(buckets[hw]) == batch_size:
            yield buckets.pop(hw)
        if (i + 1) % window == 0:
            yield from buckets.values()
            buckets.clear()
    yield from buckets.values()
