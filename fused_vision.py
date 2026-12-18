"""Dense Gemma vision projections and fused Metal head normalization."""

from functools import cache

import mlx.core as mx
from mlx import nn


@cache
def _head_kernel():
    # One SIMD group handles one 64-channel head. Each lane owns both
    # channels of a rotary pair within the same spatial axis.
    return mx.fast.metal_kernel(
        name="gemma_axial_norm",
        input_names=["packed", "qw", "kw", "cx", "sx", "cy", "sy", "eps"],
        output_names=["q", "k", "v"],
        source="""
            uint tid = thread_position_in_grid.x;
            uint lane = tid % 32;
            uint row = tid / 32;
            uint token = row / (3 * H);
            uint head = row % H;
            uint proj = row / H % 3;
            uint i = (lane / 16) * 32 + lane % 16;
            uint src = row * 64 + i;
            uint dst = (token * H + head) * 64 + i;
            float a = packed[src], b = packed[src + 16];
            float inv = metal::rsqrt(simd_sum(a*a + b*b) / 64.0f + eps);
            if (proj == 2) {
                v[dst] = T(a * inv);
                v[dst + 16] = T(b * inv);
            } else {
                auto weight = proj == 0 ? qw : kw;
                T x = T(a * inv * float(weight[i]));
                T y = T(b * inv * float(weight[i + 16]));
                uint pos = (token % (cx_shape[1] * cx_shape[0])) * 32 + lane % 16;
                T c = lane < 16 ? cx[pos] : cy[pos];
                T s = lane < 16 ? sx[pos] : sy[pos];
                auto out = proj == 0 ? q : k;
                out[dst] = T(x * c) - T(y * s);
                out[dst + 16] = T(y * c) + T(x * s);
            }
        """,
    )


def packed_heads(
    x: mx.array,
    weights: mx.array,
    attn: nn.Module,
    angles: tuple[mx.array, ...],
    heads: int,
) -> tuple[mx.array, ...]:
    batch, length, _ = x.shape
    shape = (batch, length, heads, 64)
    packed = x @ weights.T
    outputs = _head_kernel()(
        inputs=[
            packed,
            attn.q_norm.weight,
            attn.k_norm.weight,
            *angles,
            mx.array(attn.q_norm.eps),
        ],
        template=[("H", heads), ("T", x.dtype)],
        grid=(packed.size // 2, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape] * 3,
        output_dtypes=[x.dtype] * 3,
    )
    return tuple(t.transpose(0, 2, 1, 3) for t in outputs)


def pack_projections(layers: list[nn.Module]) -> tuple[mx.array, ...]:
    """Pack only compatible dense, unclipped projections on Apple GPUs."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return ()
    packed = []
    for layer in layers:
        attn = layer.self_attn
        if not (attn.q_norm.eps == attn.k_norm.eps == attn._v_norm.eps):
            return ()
        projections = (attn.q_proj, attn.k_proj, attn.v_proj)
        if any(
            p.linear.weight.shape[0] != attn.num_heads * 64
            or p.use_clipping
            or "bias" in p.linear
            or p.linear.weight.dtype != mx.bfloat16
            for p in projections
        ):
            return ()
        packed.append(mx.concatenate([p.linear.weight for p in projections]))
    mx.eval(packed)
    return tuple(packed)
