import torch

def project(emb, R):
    return torch.nn.functional.normalize(emb @ R)
