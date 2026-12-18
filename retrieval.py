"""Optional calibration and on-demand reranking for normalized image indexes."""

from collections.abc import Callable

import numpy as np


def query_bank_bias(
    images: np.ndarray,
    bank: np.ndarray,
    *,
    neighbors: int = 10,
    strength: float = 0.25,
    block_size: int = 512,
) -> np.ndarray:
    """Return one penalty per image, to subtract from text-to-image cosine scores.

    Use L2-normalized embeddings and an independent bank of domain queries.
    Cache the result alongside the image index. Temporary scores are bounded
    by block_size times the number of bank entries.
    """
    if bank.ndim != 2 or images.ndim != 2 or images.shape[1] != bank.shape[1]:
        raise ValueError("Expected two embedding matrices with matching widths")
    if not 1 <= neighbors <= len(bank) or block_size < 1:
        raise ValueError("Invalid neighbor count or block size")
    bank_t = bank.astype(np.float32, copy=False).T
    bias = np.empty(len(images), dtype=np.float32)
    for start in range(0, len(images), block_size):
        block = images[start : start + block_size].astype(np.float32, copy=False)
        scores = block @ bank_t
        scores.partition(-neighbors, axis=1)
        bias[start : start + len(block)] = strength * scores[:, -neighbors:].mean(1)
    return bias


def refine_top1(
    queries: np.ndarray,
    candidate_ids: np.ndarray,
    scores: np.ndarray,
    encode: Callable[[np.ndarray], np.ndarray],
    *,
    margin: float = 0.02,
    bank: np.ndarray | None = None,
) -> np.ndarray:
    """Return one image ID per query. Re-encode only ambiguous shortlists.

    Pass descending cosine scores and their corresponding integer image IDs,
    both shaped (queries, k). The callback receives unique IDs and must return
    normalized high-resolution vectors in that order. If bank is supplied,
    pass first-stage scores already corrected by query_bank_bias with defaults.
    """
    if (
        queries.ndim != 2
        or scores.ndim != 2
        or scores.shape != candidate_ids.shape
        or scores.shape[0] != len(queries)
        or scores.shape[1] < 2
    ):
        raise ValueError("Expected a ranked shortlist of at least two images per query")
    if not np.issubdtype(candidate_ids.dtype, np.integer) or (candidate_ids < 0).any():
        raise ValueError("Image IDs must be nonnegative integers")
    if not np.isfinite(scores).all() or (scores[:, 1:] > scores[:, :-1]).any():
        raise ValueError("Scores must be finite and sorted in descending order")
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Margin must be finite and nonnegative")

    winners = candidate_ids[:, 0].copy()
    ambiguous = scores[:, 0] - scores[:, 1] < margin
    if not ambiguous.any():
        return winners
    ids, inverse = np.unique(candidate_ids[ambiguous], return_inverse=True)
    slots = inverse.reshape(-1, scores.shape[1])
    images = encode(ids)
    if images.shape != (len(ids), queries.shape[1]):
        raise ValueError("Encoder must return one matching-width vector per unique ID")
    fine = np.einsum("qd,qkd->qk", queries[ambiguous], images[slots])
    if bank is not None:
        fine = fine - query_bank_bias(images, bank)[slots]
    winners[ambiguous] = ids[slots[np.arange(len(slots)), fine.argmax(axis=1)]]
    return winners
