import random

import torch


def build_mini_dataset(P=4, K=4, dim=16):
    images, labels = [], []
    for pid in range(P):
        center = torch.randn(dim)
        for _ in range(K):
            images.append(center + 0.01 * torch.randn(dim))
            labels.append(pid)
    return torch.stack(images), torch.tensor(labels)

