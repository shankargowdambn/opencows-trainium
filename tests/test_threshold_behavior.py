import torch
from scripts.calibrate_threshold import calibrate


def test_threshold_in_valid_range():
    embs = [
        torch.tensor([1.0, 0.0]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 1.0]),
    ]
    labels = [0, 0, 1]
    threshold = calibrate(embs, labels)
    assert -1.0 <= threshold <= 1.0

