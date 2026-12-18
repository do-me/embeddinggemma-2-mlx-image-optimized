"""Optional Metal kernels for BF16 EmbeddingGemma 2 image inference."""

from functools import cache
from typing import Any

import mlx.core as mx


@cache
def _pool_kernel():
    return mx.fast.metal_kernel(
        name="gemma_restore_pool",
        input_names=["x", "restore", "w"],
        output_names=["result"],
        source="""
        uint tid = thread_position_in_grid.x;
        uint p = tid / 768, d = tid % 768;
        uint b = p / (restore_shape[1] / 9);
        uint grid_w = w / 3;
        uint start = (p / grid_w) * 3 * w + (p % grid_w) * 3;
        float acc = 0;
        for (uint i = 0; i < 9; i++) {
            uint id = restore[start + (i / 3) * w + i % 3];
            acc += float(x[(b * x_shape[1] + id) * 768 + d]);
        }
        result[tid] = T(acc / 9.0f);
        """,
    )


def restore_pool(x: mx.array, restore: mx.array, width: int) -> mx.array:
    """Gather the nine representatives for each spatial cell directly into the mean."""
    if (
        x.ndim != 3
        or x.shape[-1] != 768
        or restore.ndim != 2
        or restore.shape[0] != x.shape[0]
        or restore.dtype != mx.int32
        or width < 3
        or width % 3
        or restore.shape[1] % (3 * width)
    ):
        raise ValueError("Expected 768-channel patches and a complete 3x3 pooling grid")
    shape = (x.shape[0], restore.shape[1] // 9, 768)
    return _pool_kernel()(
        inputs=[x, restore, mx.array(width)],
        template=[("T", x.dtype)],
        grid=(restore.size // 9 * 768, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape],
        output_dtypes=[x.dtype],
    )[0]


@cache
def _activation_kernel():
    return mx.fast.metal_kernel(
        name="gemma_geglu",
        input_names=["gate", "up"],
        output_names=["y"],
        source="""
        uint i = thread_position_in_grid.x;
        float g = gate[i], u = up[i];
        float z = 0.79788456f * g * (1.0f + 0.044715f * g * g);
        // Keep fast tanh finite for extreme activations.
        float val = 0.5f * g * (1.0f + metal::fast::tanh(metal::clamp(z, -9.f, 9.f)));
        y[i] = T(val * u);
        """,
    )


def gated_gelu(gate: mx.array, up: mx.array) -> mx.array:
    """Compute tanh GELU and the gating product in FP32, rounding once."""
    if gate.shape != up.shape or gate.dtype != up.dtype:
        raise ValueError("Expected matching gate and up projections")
    return _activation_kernel()(
        inputs=[gate, up],
        template=[("T", gate.dtype)],
        grid=(gate.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[gate.shape],
        output_dtypes=[gate.dtype],
    )[0]


@cache
def _text_kernel():
    return mx.fast.metal_kernel(
        name="gemma_text_heads",
        input_names=["x", "qw", "kw", "c", "s", "eps"],
        output_names=["q", "k", "v"],
        source="""
        uint tid = thread_position_in_grid.x;
        uint row = tid / 32, lane = tid % 32;
        uint token = row / (Q + 2*K), head = row % (Q + 2*K);
        uint start = row * D;
        uint pos = (token % c_shape[0]) * (D / 2);
        float sum = 0;
        for (uint i = lane; i < D; i += 32) {
            float a = x[start + i];
            sum += a * a;
        }
        float inv = metal::rsqrt(simd_sum(sum) / float(D) + eps);
        if (head >= Q + K) {
            uint out = (token*K + head - Q - K) * D;
            for (uint i = lane; i < D; i += 32) {
                v[out + i] = T(float(x[start + i]) * inv);
            }
        } else {
            auto weight = head < Q ? qw : kw;
            auto y = head < Q ? q : k;
            uint out = (head < Q ? token*Q + head : token*K + head - Q) * D;
            for (uint i = lane; i < D/2; i += 32) {
                T a = T(float(x[start + i]) * inv * float(weight[i]));
                T b = T(float(x[start + i + D/2]) * inv * float(weight[i + D/2]));
                y[out + i] = T(a * c[pos + i]) - T(b * s[pos + i]);
                y[out + i + D/2] = T(a * s[pos + i]) + T(b * c[pos + i]);
            }
        }
        """,
    )


def pack_text_weights(layers: list) -> tuple[mx.array, ...]:
    """Pack only dense, bias-free BF16 GQA layers with a shared RMS epsilon."""
    weights = []
    for layer in layers:
        a = layer.self_attn
        dim = a.head_dim
        heads = (a.num_heads, a.num_kv_heads, a.num_kv_heads)
        projections = (a.q_proj, a.k_proj, a.v_proj)
        if dim not in (256, 512) or not (a.q_norm.eps == a.k_norm.eps == a.v_norm.eps):
            raise ValueError("Unsupported head layout for Metal text fusion")
        for proj, n in zip(projections, heads, strict=True):
            if (
                "bias" in proj
                or proj.weight.dtype != mx.bfloat16
                or proj.weight.shape != (n * dim, 512)
            ):
                raise ValueError(
                    "Metal text fusion requires dense BF16 EmbeddingGemma 2 weights"
                )
        weights.append(mx.concatenate([proj.weight for proj in projections]))
    mx.eval(weights)
    return tuple(weights)


def text_attention(
    x: mx.array, a: Any, weight: mx.array, mask: mx.array | None, positions: mx.array
) -> mx.array:
    """Project QKV together and normalize and rotate one head per SIMD group."""
    batch, length, _ = x.shape
    dim = a.head_dim
    angles = positions.reshape(-1, 1).astype(mx.float32) * a.rope._frequencies
    y = x @ weight.T
    qs = (batch, length, a.num_heads, dim)
    ks = (batch, length, a.num_kv_heads, dim)
    heads = _text_kernel()(
        inputs=[
            y,
            a.q_norm.weight,
            a.k_norm.weight,
            mx.cos(angles).astype(x.dtype),
            mx.sin(angles).astype(x.dtype),
            mx.array(a.q_norm.eps),
        ],
        template=[
            ("T", x.dtype),
            ("Q", a.num_heads),
            ("K", a.num_kv_heads),
            ("D", dim),
        ],
        grid=(y.size // dim * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[qs, ks, ks],
        output_dtypes=[x.dtype] * 3,
    )
    out = mx.fast.scaled_dot_product_attention(
        *(t.transpose(0, 2, 1, 3) for t in heads), scale=1.0, mask=mask
    )
    return a.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, length, -1))


def text_block(
    h: mx.array,
    layer: Any,
    weight: mx.array,
    mask: mx.array | None,
    positions: mx.array,
    pli: mx.array | None,
) -> mx.array:
    update = text_attention(
        layer.input_layernorm(h), layer.self_attn, weight, mask, positions
    )
    h = h + layer.post_attention_layernorm(update)
    features = layer.pre_feedforward_layernorm(h)
    mlp = layer.mlp
    intermediate = gated_gelu(mlp.gate_proj(features), mlp.up_proj(features))
    h = h + layer.post_feedforward_layernorm(mlp.down_proj(intermediate))
    if layer.ple_block is not None:
        h = layer.ple_block(h, pli)
    return h * layer.layer_scalar
