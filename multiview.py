"""Batched multi-view sequence encoding for FastEmbeddingGemma2."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import numpy as np

from vision_ops import (
    language_forward_unpadded,
    open_image_rgb,
    truncate_and_normalize,
    vision_forward_unpadded,
)

if TYPE_CHECKING:
    from fast_eg2_mlx import FastEmbeddingGemma2


@dataclass(frozen=True)
class _MultiviewDelimiters:
    start_emb: mx.array
    v_pre_embs: list[mx.array]
    eoi_emb: mx.array
    eos_emb: mx.array


def _encode_multiview_batch(
    runner: FastEmbeddingGemma2,
    prepped_groups: list[list[tuple[np.ndarray, tuple[int, int]]]],
    b_idx: list[int],
    sig: tuple[tuple[int, int], ...],
    delims: _MultiviewDelimiters,
) -> np.ndarray:
    batch_sz, n_views = len(b_idx), len(sig)
    start = delims.start_emb
    seq_parts: list[mx.array] = [
        mx.broadcast_to(start, (batch_sz, start.shape[1], start.shape[2]))
    ]
    if len(set(sig)) == 1:
        th, tw = sig[0]
        p_h, p_w = th // runner.patch_size, tw // runner.patch_size
        geom = runner._get_vision_geom(p_h, p_w)
        flat_arr = np.stack(
            [prepped_groups[gi][vi][0] for gi in b_idx for vi in range(n_views)],
            axis=0,
        )
        vis_all = vision_forward_unpadded(
            runner.model, mx.array(flat_arr), (p_h, p_w), geom, runner.vision_arch
        ).reshape(batch_sz, n_views, -1, runner.text_hidden)
        for vi, pe in enumerate(delims.v_pre_embs):
            seq_parts.extend(
                [
                    mx.broadcast_to(pe, (batch_sz, pe.shape[1], pe.shape[2])),
                    vis_all[:, vi, :, :],
                    mx.broadcast_to(delims.eoi_emb, (batch_sz, 1, runner.text_hidden)),
                ]
            )
    else:
        for vi, (th, tw) in enumerate(sig):
            p_h, p_w = th // runner.patch_size, tw // runner.patch_size
            geom = runner._get_vision_geom(p_h, p_w)
            v_arr = np.stack([prepped_groups[gi][vi][0] for gi in b_idx], axis=0)
            vis_v = vision_forward_unpadded(
                runner.model, mx.array(v_arr), (p_h, p_w), geom, runner.vision_arch
            )
            pe = delims.v_pre_embs[vi]
            seq_parts.extend(
                [
                    mx.broadcast_to(pe, (batch_sz, pe.shape[1], pe.shape[2])),
                    vis_v,
                    mx.broadcast_to(delims.eoi_emb, (batch_sz, 1, runner.text_hidden)),
                ]
            )

    seq_parts.append(mx.broadcast_to(delims.eos_emb, (batch_sz, 1, runner.text_hidden)))
    full_seq = mx.concatenate(seq_parts, axis=1)
    emb = language_forward_unpadded(
        runner.model.language_model,
        full_seq,
        runner._get_sliding_mask(full_seq.shape[1]),
        runner._text_weights,
    )
    mx.eval(emb)
    return np.asarray(emb, dtype=np.float32)


def encode_multiview(
    runner: FastEmbeddingGemma2,
    groups: Sequence[Sequence[Any]],
    *,
    view_labels: Sequence[str] | None = None,
    header_text: str | None = None,
    max_soft_tokens: int = 140,
    batch_size: int = 8,
    num_workers: int = 8,
    truncate_dim: int | None = None,
) -> np.ndarray:
    """Encode multi-image sequences (e.g., N/E/S/W views or ground+aerial) in one pass."""
    n = len(groups)
    if n == 0:
        return np.zeros((0, truncate_dim or 768), dtype=np.float32)

    def _prep_group(srcs: Sequence[Any]) -> list[tuple[np.ndarray, tuple[int, int]]]:
        return [
            runner.resize_for_budget(open_image_rgb(s), max_soft_tokens) for s in srcs
        ]

    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        prepped_groups = list(pool.map(_prep_group, groups))

    start_ids = [runner._bos_id]
    if header_text:
        start_ids.extend(runner.tokenizer.encode(header_text, add_special_tokens=False))
    start_emb = runner._embed_token_ids(start_ids)
    eoi_emb = runner._embed_token_ids([runner._eoi_id])
    eos_emb = runner._embed_token_ids([runner._eos_id])

    shape_buckets: dict[tuple[tuple[int, int], ...], list[int]] = defaultdict(list)
    for gi, prepped in enumerate(prepped_groups):
        shape_buckets[tuple(hw for _, hw in prepped)].append(gi)

    out = np.empty((n, 768), dtype=np.float32)
    for sig, g_indices in shape_buckets.items():
        v_pre_embs: list[mx.array] = []
        for vi, _ in enumerate(sig):
            pre_v: list[int] = []
            if view_labels and vi < len(view_labels):
                pre_v.extend(
                    runner.tokenizer.encode(view_labels[vi], add_special_tokens=False)
                )
            pre_v.append(runner._boi_id)
            v_pre_embs.append(runner._embed_token_ids(pre_v))
        delims = _MultiviewDelimiters(start_emb, v_pre_embs, eoi_emb, eos_emb)
        for b0 in range(0, len(g_indices), batch_size):
            b_idx = g_indices[b0 : b0 + batch_size]
            out[b_idx] = _encode_multiview_batch(
                runner, prepped_groups, b_idx, sig, delims
            )

    return truncate_and_normalize(out, truncate_dim)
