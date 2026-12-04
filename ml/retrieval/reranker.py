"""Stage-2 Dense Patch MaxSim (Late Interaction) Re-ranker with explainable matched region output."""

from __future__ import annotations

import numpy as np


def dense_patch_maxsim(
    query_patches: np.ndarray,
    cand_patches: np.ndarray,
    *,
    foreground_keep: float = 0.65,
) -> tuple[float, tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]:
    """Compute symmetric Chamfer/MaxSim similarity over salient spatial patches.

    Args:
        query_patches: [H, W, D] patch features (pre-L2-normalized or raw).
        cand_patches:  [H, W, D] patch features.
        foreground_keep: fraction of highest-norm patches kept to suppress white background bias.

    Returns:
        (score, query_hot_grid_box, cand_hot_grid_box) where grid boxes are (col0, row0, col1, row1).
    """
    qh, qw, qd = query_patches.shape
    ch, cw, cd = cand_patches.shape
    q_flat = query_patches.reshape(-1, qd).astype(np.float32)
    c_flat = cand_patches.reshape(-1, cd).astype(np.float32)

    q_norms = np.linalg.norm(q_flat, axis=1)
    c_norms = np.linalg.norm(c_flat, axis=1)
    q_unit = q_flat / np.maximum(q_norms[:, None], 1e-6)
    c_unit = c_flat / np.maximum(c_norms[:, None], 1e-6)

    # Suppress flat background patches by keeping patches whose deviation from mean feature is salient.
    q_sal = np.linalg.norm(q_unit - q_unit.mean(axis=0, keepdims=True), axis=1)
    c_sal = np.linalg.norm(c_unit - c_unit.mean(axis=0, keepdims=True), axis=1)

    q_k = max(4, int(round(len(q_sal) * foreground_keep)))
    c_k = max(4, int(round(len(c_sal) * foreground_keep)))
    q_idx = np.argsort(q_sal)[-q_k:]
    c_idx = np.argsort(c_sal)[-c_k:]

    sim = q_unit[q_idx] @ c_unit[c_idx].T  # [q_k, c_k]
    q_to_c = sim.max(axis=1)
    c_to_q = sim.max(axis=0)
    score = float(0.5 * (q_to_c.mean() + c_to_q.mean()))

    # Extract top-25% strongest matched patches on each image as an explainable match region.
    top_q = q_idx[np.argsort(q_to_c)[-max(2, q_k // 4):]]
    top_c = c_idx[np.argsort(c_to_q)[-max(2, c_k // 4):]]

    def grid_box(indices: np.ndarray, width: int) -> tuple[int, int, int, int]:
        rows, cols = indices // width, indices % width
        return int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1

    return score, grid_box(top_q, qw), grid_box(top_c, cw)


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
