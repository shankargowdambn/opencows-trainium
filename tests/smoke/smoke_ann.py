import torch
from inference.ann_faiss import build_index


def test_smoke_ann():
    embs = torch.randn(10, 8).numpy()
    index = build_index(embs)
    D, I = index.search(embs[:1].astype("float32"), 1)
    assert I[0][0] >= 0

