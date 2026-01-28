from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Union

import torch
import torch.nn as nn


class BackboneEmbedder(nn.Module):
    """
    Inference-time embedder compatible with the training backbone.

    It loads the ResNet50 backbone and replaces fc with an embedding layer.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        # Load the base model
        # Use weights=None for pretrained=False (modern torchvision API)
        self.backbone: nn.Module = torch.hub.load("pytorch/vision", "resnet50", weights=None)  # type: ignore
        # 1. FIX: Keep track of in_features (2048 for ResNet50)
        in_features = int(self.backbone.fc.in_features)  # type: ignore
        # 2. FIX: Replace the fc layer with your embedding layer
        self.backbone.fc = nn.Linear(in_features, embed_dim)
        
        
        
        # self.backbone = torch.hub.load("pytorch/vision", "resnet50", pretrained=False)
        # self.backbone.fc = nn.Linear(2048, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The native ResNet forward() already handles: 
        # convs -> adaptive_avg_pool -> flatten -> fc
        emb = self.backbone(x)
        # 3. FIX: Normalize for distance-based tasks (e.g., Triplet Loss or Retrieval)
        return torch.nn.functional.normalize(emb, dim=1)


@dataclass(frozen=True)
class Embedder:
    model: BackboneEmbedder
    device: torch.device

    @torch.inference_mode()
    def embed_batch(self, batch_chw: torch.Tensor) -> torch.Tensor:
        """
        batch_chw: float tensor [B,3,H,W] in [0,1]
        returns: float tensor [B,D] normalized
        """
        batch_chw = batch_chw.to(self.device)
        return self.model(batch_chw)


def load_embedder(
    *,
    embed_dim: int,
    weights_path: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Embedder:
    dev = torch.device(device) if device is not None else torch.device("cpu")
    model = BackboneEmbedder(embed_dim=embed_dim).to(dev).eval()

    if weights_path:
        state = torch.load(weights_path, map_location="cpu")
        # Support either raw state_dict or a checkpoint dict.
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        # Training state_dict contains backbone + arcface head; load what we can.
        model.load_state_dict(state, strict=False)

    return Embedder(model=model, device=dev)
