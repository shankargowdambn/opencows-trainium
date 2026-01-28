import torch
import torch.nn.functional as F

def decide(query, gallery, threshold):
    sims = F.cosine_similarity(query.unsqueeze(0), gallery, dim=1)
    best, idx = sims.max(dim=0)
    if best >= threshold:
        return idx.item(), best.item(), "ACCEPT"
    return None, best.item(), "REJECT"
