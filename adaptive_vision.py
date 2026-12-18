"""Content-dependent pruning on a checkerboard of Gemma vision patches."""

from functools import cache

import mlx.core as mx
import numpy as np


@cache
def _match():
    # Each SIMD group compares one candidate with its axial neighbors.
    # All four neighbors have opposite parity, so none can be removed.
    return mx.fast.metal_kernel(
        name="match_neighbors",
        input_names=["x", "candidates", "width"],
        output_names=["scores", "matches"],
        source="""
        uint W = width, C = candidates_shape[0], L = x_shape[1];
        uint row = thread_position_in_grid.x / 32;
        uint lane = thread_position_in_grid.x % 32;
        uint token = candidates[row % C];
        uint image = row / C;
        uint y = token / W, col = token % W;
        uint base = image * L;
        float best = -1.5f;
        uint nearest = col ? token-1 : token+1;
        for (int j=0; j<4; ++j) {
            if ((j==0 && !col) || (j==1 && col+1==W) ||
                (j==2 && !y) || (j==3 && token+W>=L)) continue;
            uint neighbor = j == 0 ? token-1 : j == 1 ? token+1 : j == 2 ? token-W : token+W;
            float xx = 0, yy = 0, xy = 0;
            for (uint d=lane; d<768; d+=32) {
                float a = x[(base+token)*768+d];
                float b = x[(base+neighbor)*768+d];
                xy += a*b;
                xx += a*a;
                yy += b*b;
            }
            float sim = simd_sum(xy) * metal::rsqrt(metal::max(simd_sum(xx)*simd_sum(yy),1.e-20f));
            if (sim > best) {best = sim; nearest = neighbor;}
        }
        if (lane==0) {
            if (CENTER) {
                float dx = float(col) / float(W - 1) - 0.5f;
                float dy = float(y) / float(L / W - 1) - 0.5f;
                best += 0.25f * (dx*dx + dy*dy);
            }
            scores[row] = best;
            matches[row] = nearest;
        }
      """,
    )


def patch_routes(
    hidden: mx.array, width: int, fraction: float, *, preserve_center: bool = False
) -> tuple[mx.array, mx.array]:
    """Map packed positions to original patch IDs and each patch back to a packed slot."""
    batch, length, channels = hidden.shape
    if (
        not 0 < fraction <= 0.5
        or channels != 768
        or width < 3
        or length < 3 * width
        or length % width
    ):
        raise ValueError(
            "Expected a complete 768-channel grid and reduction in (0, 0.5]"
        )
    indices = np.arange(length, dtype=np.int32)
    candidates = mx.array(indices[(indices // width + indices % width) % 2 == 1])
    count = candidates.size
    scores, neighbors = _match()(
        inputs=[hidden, candidates, mx.array(width)],
        template=[("CENTER", preserve_center)],
        grid=(batch * count * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, count)] * 2,
        output_dtypes=[mx.float32, mx.int32],
    )
    locations = mx.broadcast_to(candidates, (batch, count))
    # -2 sorts every protected patch before every valid cosine similarity.
    priority = mx.put_along_axis(
        mx.full((batch, length), -2.0), locations, scores, axis=1
    )
    order = mx.argsort(priority, axis=1).astype(mx.int32)
    keep = max(length - count, round(length * (1 - fraction)))
    slots = mx.argsort(order, axis=1).astype(mx.int32)
    partners = mx.put_along_axis(
        mx.broadcast_to(mx.arange(length), (batch, length)),
        locations,
        neighbors,
        axis=1,
    )
    restore = mx.where(slots < keep, slots, mx.take_along_axis(slots, partners, axis=1))
    return order[:, :keep], restore


def attention_bias(restore: mx.array, length: int, dtype: mx.Dtype) -> mx.array:
    """Give each representative the softmax mass of all patches it replaces."""
    batch = restore.shape[0]
    counts = mx.zeros((batch, length), dtype=mx.float32)
    counts = counts.at[mx.arange(batch)[:, None], restore].add(mx.ones(restore.shape))
    return mx.log(counts)[:, None, None, :].astype(dtype)
