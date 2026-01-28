import torch
import torch.nn as nn
from training.arcface import ArcFace
from tests.smoke.mini_dataset import build_mini_dataset


def test_smoke_training():
    X, y = build_mini_dataset()
    model = nn.Linear(X.size(1), 8)
    arc = ArcFace(8, out_features=4)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    emb = model(X)
    logits = arc(emb, y)
    loss = loss_fn(logits, y)
    loss.backward()
    opt.step()

    assert loss.item() > 0

