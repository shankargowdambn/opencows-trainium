from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import torch


def _utc_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def save_gallery(gallery: Dict[str, Any], base_dir: str, *, tag: str = "gallery") -> str:
    """
    Saves a gallery dict to a versioned path:
      <base_dir>/<tag>-<timestamp>.pt
    """
    os.makedirs(base_dir, exist_ok=True)
    path = os.path.join(base_dir, f"{tag}-{_utc_ts()}.pt")
    torch.save(gallery, path)
    return path


def load_gallery(path: str) -> Dict[str, Any]:
    return torch.load(path, map_location="cpu")


def latest_gallery(base_dir: str, *, tag: str = "gallery") -> Optional[str]:
    if not os.path.isdir(base_dir):
        return None
    candidates = [
        os.path.join(base_dir, f)
        for f in os.listdir(base_dir)
        if f.startswith(f"{tag}-") and f.endswith(".pt")
    ]
    if not candidates:
        return None
    candidates.sort()
    return candidates[-1]
