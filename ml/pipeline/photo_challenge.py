"""Deterministic projective badge composites for retrieval regression testing."""

from __future__ import annotations

import numpy as np
from PIL import Image


def project_badge(scene, logo, rng, area):
    """Apply a projective warp, directional shadow and a soft specular highlight.

    Area is the fraction of the frame covered by the projected badge polygon.
    The original logo aspect ratio is preserved on the badge before projection.
    """
    side = 192
    badge = Image.new("RGB", (side, side), (237, 237, 232))
    logo = logo.convert("RGB")
    logo.thumbnail((168, 168), Image.Resampling.LANCZOS)
    badge.paste(logo, ((side - logo.width) // 2, (side - logo.height) // 2))
    y, x = np.mgrid[0:1:complex(side), 0:1:complex(side)]
    shadow = 1.0 - 0.48 / (1.0 + np.exp(24 * (x + 0.25 * y - 0.59)))
    glare = 0.8 * np.exp(-((x - 0.72 + 0.25 * y) / 0.11) ** 2 - ((y - 0.38) / 0.47) ** 2)
    pixels = np.asarray(badge, dtype=np.float32) * shadow[..., None]
    pixels += (255.0 - pixels) * glare[..., None]
    badge = Image.fromarray(pixels.astype(np.uint8)).convert("RGBA")

    quad = np.array([[0.0, 0.15], [0.86, 0.0], [1.0, 0.73], [0.13, 1.0]])
    if rng.integers(2):
        quad[:, 0] = 1.0 - quad[:, 0]
    qx, qy = quad.T
    polygon_area = abs(float(qx @ np.roll(qy, -1) - qy @ np.roll(qx, -1))) / 2
    width, height = scene.size
    scale = np.sqrt(area * width * height / polygon_area)
    quad = quad * scale + [rng.uniform(8, width - scale - 8), rng.uniform(8, height - scale - 8)]
    rows, rhs = [], []
    for (qx, qy), (u, v) in zip(quad, ((0, 0), (side, 0), (side, side), (0, side))):
        rows.extend(([qx, qy, 1, 0, 0, 0, -u * qx, -u * qy], [0, 0, 0, qx, qy, 1, -v * qx, -v * qy]))
        rhs.extend((u, v))
    coeffs = np.linalg.solve(np.asarray(rows), rhs)
    warped = badge.transform(scene.size, Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BICUBIC)
    result = scene.copy()
    result.paste(warped, mask=warped.getchannel("A"))
    return result, list(warped.getbbox())
