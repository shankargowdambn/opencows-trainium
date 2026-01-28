import torch

def drift_score(old_c, new_c):
    return 1 - torch.cosine_similarity(old_c, new_c, dim=0).item()
