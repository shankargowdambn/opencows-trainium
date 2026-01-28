import torch
from inference.decision import decide


def test_smoke_inference():
    gallery = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    query = torch.tensor([1.0, 0.0])

    idx, sim, decision = decide(query, gallery, threshold=0.5)
    assert decision == "ACCEPT"
    assert idx == 0

