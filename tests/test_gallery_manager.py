import torch
from gallery.manager import update_identity


def test_update_identity_centroid_and_version():
    emb1 = torch.tensor([1.0, 0.0])
    emb2 = torch.tensor([0.0, 1.0])

    identity = {"exemplars": [], "version": 0}

    identity = update_identity(identity, emb1, K=2)
    assert identity["version"] == 1
    assert len(identity["exemplars"]) == 1

    identity = update_identity(identity, emb2, K=2)
    assert identity["version"] == 2
    assert len(identity["exemplars"]) == 2

    centroid = identity["centroid"]
    assert torch.allclose(centroid, torch.tensor([0.5, 0.5]))

