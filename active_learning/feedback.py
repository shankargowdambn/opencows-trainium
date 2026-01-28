from __future__ import annotations

from typing import Any, Dict, Hashable, Optional

import torch

from gallery.manager import update_identity


def apply_feedback(
    gallery: Dict[Hashable, Dict[str, Any]],
    *,
    embedding: torch.Tensor,
    identity_id: Hashable,
    accept_as_identity: bool,
    exemplars_k: int = 8,
) -> Dict[Hashable, Dict[str, Any]]:
    """
    Human-in-the-loop update:
    - If accepted, update/insert the identity with the new embedding.
    - If rejected, no-op (kept for audit; caller can log separately).
    """
    if not accept_as_identity:
        return gallery

    ident = gallery.get(identity_id, {"exemplars": [], "version": 0})
    gallery[identity_id] = update_identity(ident, embedding, K=exemplars_k)
    return gallery


def mark_unknown(gallery: Dict[Hashable, Dict[str, Any]], *, embedding: torch.Tensor) -> None:
    """
    Optional hook: in production you may track unknowns separately.
    This is intentionally a no-op placeholder for now.
    """
    _ = (gallery, embedding)
