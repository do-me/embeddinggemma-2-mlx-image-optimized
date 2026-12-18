"""High-throughput native MLX engine for google/embeddinggemma-2 (Vision + Text)."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_vlm.embedding_loader import load_embedding_model
from mlx_vlm.models.gemma4.processing_gemma4 import (
    get_aspect_ratio_preserving_size,
)
from mlx_vlm.utils import get_model_path, load_config, load_processor
from PIL import Image
from transformers import AutoTokenizer

from adaptive_vision import PatchSelector
from fused_vision import pack_projections
from metal_ops import pack_text_weights
from multiview import encode_multiview
from vision_ops import (
    VisionArch,
    _stream_batches,
    build_vision_bucket_cache,
    language_forward_unpadded,
    open_image_rgb,
    read_tar_members_grouped,
    row_zscore_similarity,
    truncate_and_normalize,
    vision_forward_unpadded,
)

__all__ = [
    "FastEmbeddingGemma2",
    "open_image_rgb",
    "read_tar_members_grouped",
    "row_zscore_similarity",
    "truncate_and_normalize",
]


class FastEmbeddingGemma2:
    """Compiled, aspect-bucketed, audio-free MLX runner for google/embeddinggemma-2."""

    def __init__(
        self,
        repo_or_path: str | Path = "mlx-community/embeddinggemma-2-bf16",
        *,
        drop_audio: bool = True,
        use_fast_rms_norm: bool = True,
        compile_forward: bool = True,
        fuse_vision: bool = True,
        patch_reduction: float = 0.0,
        fast_patch_limit: int | None = None,
        patch_selector: str | Path | None = None,
        selector_mix: float = 0.25,
        reduction_layer: int = 2,
        quantize_vision_bits: int | None = None,
        quantize_vision_group_size: int = 64,
    ) -> None:
        if not 0 <= patch_reduction <= 0.5:
            raise ValueError("patch_reduction must be between 0 and 0.5")
        if not isinstance(reduction_layer, int) or not 0 <= reduction_layer < 16:
            raise ValueError("reduction_layer must be an integer in [0, 15]")
        selector = PatchSelector.load(
            patch_selector, selector_mix, fast_patch_limit, reduction_layer
        )
        if fast_patch_limit is not None:
            if type(fast_patch_limit) is not int or fast_patch_limit < 1:
                raise ValueError("fast_patch_limit must be a positive integer")
            if patch_reduction or not fuse_vision or quantize_vision_bits is not None:
                raise ValueError(
                    "fast_patch_limit requires fused BF16 vision and replaces patch_reduction"
                )
        if (patch_reduction or fast_patch_limit is not None) and (
            not mx.metal.is_available() or mx.default_device() != mx.gpu
        ):
            raise ValueError("Content-adaptive patch reduction requires a Metal GPU")
        self.repo_or_path = str(repo_or_path)
        self.model_path = get_model_path(self.repo_or_path)
        cfg = load_config(self.model_path)
        if drop_audio:
            cfg = dict(cfg)
            cfg["audio_config"] = None

        self.model = load_embedding_model(self.model_path, config=cfg)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.compile_forward = compile_forward

        if quantize_vision_bits is not None:
            nn.quantize(
                self.model.vision_tower.encoder,
                group_size=quantize_vision_group_size,
                bits=quantize_vision_bits,
            )

        if selector is not None:
            projection = self.model.embed_vision.embedding_projection
            projection.weight = selector.fold_projector(projection.weight)
        mx.eval(self.model.parameters())
        self.prompts = self._load_prompts()
        self._init_arch_constants(
            use_fast_rms_norm,
            fuse_vision,
            patch_reduction,
            reduction_layer,
            fast_patch_limit,
            selector,
        )
        self._vision_geom_cache: dict[tuple[int, int], tuple[mx.array, ...]] = {}
        self._compiled_image_fns: dict[
            tuple[Any, ...], Callable[[mx.array], mx.array]
        ] = {}
        self._text_delim_cache: dict[tuple[int, ...], mx.array] = {}
        self._sliding_mask_cache: dict[int, mx.array] = {}

    @cached_property
    def processor(self) -> Any:
        """Load the optional full multimodal processor only on request."""
        return load_processor(self.model_path)

    def _load_prompts(self) -> dict[str, str]:
        st_cfg_path = self.model_path / "config_sentence_transformers.json"
        if not st_cfg_path.exists():
            return {}
        return dict(
            json.loads(st_cfg_path.read_text(encoding="utf-8")).get("prompts", {})
        )

    def _init_arch_constants(
        self,
        use_fast_rms_norm: bool,
        fuse_vision: bool,
        patch_reduction: float,
        reduction_layer: int,
        fast_patch_limit: int | None,
        selector: PatchSelector | None,
    ) -> None:
        vcfg = self.model.config.vision_config
        tcfg = self.model.config.text_config
        self.patch_size = int(vcfg.patch_size)
        self.pool_k = int(vcfg.pooling_kernel_size)
        self.vis_head_dim = int(vcfg.head_dim)
        self.vis_rope_theta = float(vcfg.rope_parameters["rope_theta"])
        self.text_hidden = int(tcfg.hidden_size)
        self.text_scale = self.text_hidden**0.5
        self.sliding_window = int(tcfg.sliding_window)
        self.dtype = mx.bfloat16
        self.vision_arch = VisionArch(
            patch_size=self.patch_size,
            pool_k=self.pool_k,
            vis_hidden=int(vcfg.hidden_size),
            vis_heads=int(vcfg.num_attention_heads),
            vis_head_dim=self.vis_head_dim,
            vis_root_hidden=int(vcfg.hidden_size) ** 0.5,
            dtype=self.dtype,
            use_fast_rms_norm=use_fast_rms_norm,
            patch_reduction=patch_reduction,
            fast_patch_limit=fast_patch_limit,
            selector=selector,
            reduction_layer=reduction_layer,
            packed_qkv=pack_projections(self.model.vision_tower.encoder.layers)
            if fuse_vision and use_fast_rms_norm and self.vis_head_dim == 64
            else (),
        )
        self._text_weights = ()
        if fast_patch_limit is not None:
            if (
                not self.vision_arch.packed_qkv
                or self.pool_k != 3
                or vcfg.hidden_size != 768
            ):
                raise ValueError(
                    "Fast patch limits require the standard BF16 Gemma 2 vision tower"
                )
            self._text_weights = pack_text_weights(self.model.language_model.layers)
        bos_cfg = getattr(tcfg, "bos_token_id", None)
        eos_cfg = getattr(tcfg, "eos_token_id", None)
        self._bos_id = int(
            bos_cfg if bos_cfg is not None else self.tokenizer.bos_token_id
        )
        self._eos_id = int(
            eos_cfg if eos_cfg is not None else self.tokenizer.eos_token_id
        )
        self._boi_id = int(self.model.config.boi_token_id)
        self._eoi_id = int(self.model.config.eoi_token_id)

    def _get_vision_geom(self, p_h: int, p_w: int) -> tuple[mx.array, ...]:
        geom = self._vision_geom_cache.get((p_h, p_w))
        if geom is None:
            geom = build_vision_bucket_cache(
                p_h,
                p_w,
                self.model.vision_tower.patch_embedder.position_embedding_table,
                self.vis_head_dim,
                self.vis_rope_theta,
                self.dtype,
            )
            self._vision_geom_cache[(p_h, p_w)] = geom
        return geom

    def _embed_token_ids(self, token_ids: Sequence[int]) -> mx.array:
        key = tuple(token_ids)
        cached = self._text_delim_cache.get(key)
        if cached is not None:
            return cached
        ids_arr = mx.array([list(key)], dtype=mx.int32)
        emb = self.model.language_model.embed_tokens(ids_arr) * mx.array(
            self.text_scale, dtype=self.dtype
        )
        emb = emb.astype(self.dtype)
        mx.eval(emb)
        self._text_delim_cache[key] = emb
        return emb

    def _get_sliding_mask(self, seq_len: int) -> mx.array | None:
        if seq_len <= self.sliding_window + 1:
            return None
        cached = self._sliding_mask_cache.get(seq_len)
        if cached is not None:
            return cached
        pos = mx.arange(seq_len)
        mask = (mx.abs(pos[:, None] - pos[None, :]) <= self.sliding_window)[None, None]
        mx.eval(mask)
        self._sliding_mask_cache[seq_len] = mask
        return mask

    def _get_image_forward(
        self,
        p_h: int,
        p_w: int,
        prefix_ids: tuple[int, ...],
        suffix_ids: tuple[int, ...],
    ) -> Callable[[mx.array], mx.array]:
        key = (p_h, p_w, prefix_ids, suffix_ids)
        fn = self._compiled_image_fns.get(key)
        if fn is not None:
            return fn

        geom = self._get_vision_geom(p_h, p_w)
        pre_emb = self._embed_token_ids(prefix_ids)
        suf_emb = self._embed_token_ids(suffix_ids)
        n_soft = (p_h // self.pool_k) * (p_w // self.pool_k)
        sliding_mask = self._get_sliding_mask(
            pre_emb.shape[1] + n_soft + suf_emb.shape[1]
        )

        def _forward(pixels_u8: mx.array) -> mx.array:
            batch_sz = pixels_u8.shape[0]
            vis_emb = vision_forward_unpadded(
                self.model, pixels_u8, (p_h, p_w), geom, self.vision_arch
            )
            pre = mx.broadcast_to(
                pre_emb, (batch_sz, pre_emb.shape[1], pre_emb.shape[2])
            )
            suf = mx.broadcast_to(
                suf_emb, (batch_sz, suf_emb.shape[1], suf_emb.shape[2])
            )
            seq = mx.concatenate([pre, vis_emb, suf], axis=1)
            return language_forward_unpadded(
                self.model.language_model, seq, sliding_mask, self._text_weights
            )

        if self.compile_forward:
            _forward = mx.compile(_forward)
        self._compiled_image_fns[key] = _forward
        return _forward

    def resize_for_budget(
        self, img: Image.Image, max_soft_tokens: int
    ) -> tuple[np.ndarray, tuple[int, int]]:
        if (
            not isinstance(max_soft_tokens, (int, np.integer))
            or not 49 <= max_soft_tokens <= 1120
        ):
            raise ValueError(
                f"max_soft_tokens must be an integer in [49, 1120], got {max_soft_tokens}"
            )
        max_patches = int(max_soft_tokens) * (self.pool_k**2)
        w, h = img.size
        th, tw = get_aspect_ratio_preserving_size(
            h, w, self.patch_size, max_patches, self.pool_k
        )
        if (tw, th) != (w, h):
            img = img.resize((tw, th), Image.Resampling.BICUBIC)
        return np.asarray(img, dtype=np.uint8), (th, tw)

    def _build_image_delimiters(
        self, text_prefix: str | None, text_suffix: str | None
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        prefix_tokens = [self._bos_id]
        if text_prefix:
            prefix_tokens.extend(
                self.tokenizer.encode(text_prefix, add_special_tokens=False)
            )
        prefix_tokens.append(self._boi_id)

        suffix_tokens = [self._eoi_id]
        if text_suffix:
            suffix_tokens.extend(
                self.tokenizer.encode(text_suffix, add_special_tokens=False)
            )
        suffix_tokens.append(self._eos_id)
        return tuple(prefix_tokens), tuple(suffix_tokens)

    def _run_bucket_batches(
        self,
        batches: Iterator[list[tuple[int, np.ndarray]]],
        prefix_key: tuple[int, ...],
        suffix_key: tuple[int, ...],
        out: np.ndarray,
    ) -> None:
        pending: tuple[list[int], mx.array] | None = None

        def collect(indices: list[int], result: mx.array) -> None:
            mx.eval(result)
            out[indices] = np.asarray(result, dtype=np.float32)

        for items in batches:
            th, tw = items[0][1].shape[:2]
            fwd = self._get_image_forward(
                th // self.patch_size, tw // self.patch_size, prefix_key, suffix_key
            )
            batch = np.stack([arr for _, arr in items])
            result = fwd(mx.array(batch))
            mx.async_eval(result)
            if pending is not None:
                collect(*pending)
            pending = ([idx for idx, _ in items], result)
        if pending is not None:
            collect(*pending)

    def encode_images(
        self,
        sources: Sequence[Any],
        *,
        max_soft_tokens: int = 280,
        batch_size: int = 16,
        num_workers: int = 8,
        text_prefix: str | None = None,
        text_suffix: str | None = None,
        truncate_dim: int | None = None,
        pre_decoded: bool = False,
    ) -> np.ndarray:
        """Encode images with exact aspect-ratio bucketing and bounded CPU prefetch."""
        n = len(sources)
        if n == 0:
            return np.zeros((0, truncate_dim or 768), dtype=np.float32)

        prefix_key, suffix_key = self._build_image_delimiters(text_prefix, text_suffix)

        def _prep_one(src: Any) -> tuple[np.ndarray, tuple[int, int]]:
            img = (
                src
                if (pre_decoded and isinstance(src, Image.Image))
                else open_image_rgb(src)
            )
            return self.resize_for_budget(img, max_soft_tokens)

        out = np.empty((n, 768), dtype=np.float32)
        with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
            batches = _stream_batches(pool, _prep_one, sources, batch_size, num_workers)
            self._run_bucket_batches(batches, prefix_key, suffix_key, out)

        return truncate_and_normalize(out, truncate_dim)

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        prompt_name: str | None = None,
        custom_prefix: str | None = None,
        batch_size: int = 64,
        truncate_dim: int | None = None,
    ) -> np.ndarray:
        """Encode texts with task prefixes and length-sorted batching."""
        n = len(texts)
        if n == 0:
            return np.zeros((0, truncate_dim or 768), dtype=np.float32)

        prefix = ""
        if custom_prefix is not None:
            prefix = custom_prefix
        elif prompt_name is not None:
            if prompt_name not in self.prompts:
                raise ValueError(
                    f"Unknown prompt_name '{prompt_name}'. Available: {sorted(self.prompts)}"
                )
            prefix = self.prompts[prompt_name]

        formatted = [f"{prefix}{t}" for t in texts]
        order = sorted(range(n), key=lambda i: len(formatted[i]))
        out = np.empty((n, 768), dtype=np.float32)

        for b0 in range(0, n, batch_size):
            idxs = order[b0 : b0 + batch_size]
            toks = self.tokenizer(
                [formatted[i] for i in idxs],
                padding=True,
                truncation=True,
                max_length=8192,
                return_tensors="np",
            )
            embs_mx = self.model(
                input_ids=mx.array(toks["input_ids"]),
                attention_mask=mx.array(toks["attention_mask"]),
            ).text_embeds
            mx.eval(embs_mx)
            out[idxs] = np.asarray(embs_mx, dtype=np.float32)

        return truncate_and_normalize(out, truncate_dim)

    def encode_multiview_groups(
        self,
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
        return encode_multiview(
            self,
            groups,
            view_labels=view_labels,
            header_text=header_text,
            max_soft_tokens=max_soft_tokens,
            batch_size=batch_size,
            num_workers=num_workers,
            truncate_dim=truncate_dim,
        )
