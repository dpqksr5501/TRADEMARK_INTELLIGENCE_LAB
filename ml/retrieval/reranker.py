"""Stage-2 Dense Patch MaxSim (Late Interaction) Re-ranker with explainable matched region output."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SalientPatches:
    vectors: np.ndarray
    indices: np.ndarray
    width: int


def prepare_salient_patches(patches: np.ndarray, foreground_keep: float = 0.65) -> SalientPatches:
    """Normalize a patch grid and keep the most salient spatial descriptors."""
    _, width, dim = patches.shape
    flat = patches.reshape(-1, dim).astype(np.float32, copy=False)
    norms = np.linalg.norm(flat, axis=1)
    unit = flat / np.maximum(norms[:, None], 1e-6)
    salience = np.linalg.norm(unit - unit.mean(axis=0, keepdims=True), axis=1)
    count = max(4, int(round(len(salience) * foreground_keep)))
    indices = np.argsort(salience)[-count:]
    return SalientPatches(unit[indices], indices, width)


def dense_patch_maxsim(
    query_patches: np.ndarray,
    cand_patches: np.ndarray,
    *,
    foreground_keep: float = 0.65,
    top_match_ratio: float = 0.60,
) -> tuple[float, tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]:
    """Compute occlusion-robust Top-K Truncated Chamfer/MaxSim similarity over salient spatial patches.

    Args:
        query_patches: [H, W, D] patch features (pre-L2-normalized or raw).
        cand_patches:  [H, W, D] patch features.
        foreground_keep: fraction of most salient patches kept to suppress white background bias.
        top_match_ratio: fraction of strongest matched patches averaged (drops occluded 30-40% patches).

    Returns:
        (score, query_hot_grid_box, cand_hot_grid_box) where grid boxes are (col0, row0, col1, row1).
    """
    query = prepare_salient_patches(query_patches, foreground_keep)
    candidate = prepare_salient_patches(cand_patches, foreground_keep)
    return prepared_patch_maxsim(query, candidate, top_match_ratio=top_match_ratio)


def prepared_patch_maxsim(query: SalientPatches, candidate: SalientPatches, *, top_match_ratio: float = 0.60):
    """Reuse prepared descriptors across a shortlist while preserving spatial evidence."""
    sim = query.vectors @ candidate.vectors.T
    q_to_c = sim.max(axis=1)
    c_to_q = sim.max(axis=0)
    q_keep = max(3, int(round(len(q_to_c) * top_match_ratio)))
    c_keep = max(3, int(round(len(c_to_q) * top_match_ratio)))
    q_top = np.sort(q_to_c)[-q_keep:]
    c_top = np.sort(c_to_q)[-c_keep:]
    score = float(0.5 * (q_top.mean() + c_top.mean()))

    # Extract top-25% strongest matched patches on each image as an explainable match region.
    top_q = query.indices[np.argsort(q_to_c)[-max(2, len(q_to_c) // 4):]]
    top_c = candidate.indices[np.argsort(c_to_q)[-max(2, len(c_to_q) // 4):]]

    def grid_box(indices: np.ndarray, width: int) -> tuple[int, int, int, int]:
        rows, cols = indices // width, indices % width
        return int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1

    return score, grid_box(top_q, query.width), grid_box(top_c, candidate.width)


def grid_box_to_pixels(grid_box: tuple[int, int, int, int], grid_hw: tuple[int, int], image_size: tuple[int, int]) -> list[int]:
    c0, r0, c1, r1 = grid_box
    gh, gw = grid_hw
    w, h = image_size
    return [
        max(0, int(round(c0 * w / gw))),
        max(0, int(round(r0 * h / gh))),
        min(w, int(round(c1 * w / gw))),
        min(h, int(round(r1 * h / gh))),
    ]
