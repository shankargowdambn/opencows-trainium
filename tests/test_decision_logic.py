import torch
from inference.decision import decide


def test_accept_when_above_threshold():
    gallery = torch.tensor([[1.0, 0.0]])
    query = torch.tensor([1.0, 0.0])
    idx, sim, decision = decide(query, gallery, threshold=0.9)
    assert decision == "ACCEPT"
    assert idx == 0


def test_reject_when_below_threshold():
    gallery = torch.tensor([[1.0, 0.0]])
    query = torch.tensor([0.0, 1.0])
    idx, sim, decision = decide(query, gallery, threshold=0.9)
    assert decision == "REJECT"
    assert idx is None

