from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np


@dataclass
class CameraStats:
    n_images: int = 0
    mean_blur: float = 0.0


def update_running_mean(mean: float, n: int, x: float) -> float:
    return mean + (x - mean) / max(1, n)


def compute_camera_stats(
    camera_ids: Iterable[str],
    blur_scores: Iterable[float],
) -> Dict[str, CameraStats]:
    """
    Aggregates per-camera counts and mean blur score.
    """
    out: Dict[str, CameraStats] = {}
    for cid, blur in zip(camera_ids, blur_scores):
        s = out.get(cid) or CameraStats()
        s.n_images += 1
        s.mean_blur = update_running_mean(s.mean_blur, s.n_images, float(blur))
        out[cid] = s
    return out


def blur_score(img: np.ndarray) -> float:
    """
    Simple sharpness proxy: variance of pixel intensities.
    """
    return float(np.var(img))
