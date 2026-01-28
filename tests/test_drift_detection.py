import torch
from gallery.drift import drift_score


def test_drift_score_zero_for_same_vector():
    v = torch.tensor([1.0, 0.0])
    assert drift_score(v, v) == 0.0


def test_drift_score_positive_for_different_vectors():
    v1 = torch.tensor([1.0, 0.0])
    v2 = torch.tensor([0.0, 1.0])
    score = drift_score(v1, v2)
    assert score > 0.0

