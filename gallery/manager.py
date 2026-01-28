import torch

def update_identity(identity, new_emb, K=8):
    embs = identity.get("exemplars", []) + [new_emb]
    embs = embs[-K:]
    centroid = torch.stack(embs).mean(0)
    identity.update({
        "centroid": centroid,
        "exemplars": embs,
        "version": identity.get("version", 0) + 1
    })
    return identity
