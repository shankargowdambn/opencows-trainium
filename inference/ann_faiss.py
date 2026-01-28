from operator import index
import faiss, numpy as np

def build_index(embs):
    dim = embs.shape[1]
    index = faiss.IndexHNSWFlat(dim, 32)
    if embs is not None and embs.shape[0] > 0:  # Check if embs is defined and not empty
        if embs.shape[0] > 0:  # Ensure embs is not empty before adding
            index.add(embs.astype("float32").reshape(-1, dim),32)  # Ensure embs is defined and has the correct shape
    return index
