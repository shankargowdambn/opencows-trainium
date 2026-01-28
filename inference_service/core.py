import torch
import torch.nn.functional as F


def infer_embedding(query_emb, index, ids, threshold):
    q = query_emb.numpy().astype("float32").reshape(1, -1)
    sims, idxs = index.search(q, 2)

    best_sim = sims[0][0]
    best_idx = idxs[0][0]
    second = sims[0][1]

    decision = "ACCEPT" if best_sim >= threshold else "REJECT"
    confidence = max(0.0, min(1.0, (best_sim - second) / (1.0 - threshold)))

    return {
        "decision": decision,
        "identity": ids[best_idx] if decision == "ACCEPT" else None,
        "similarity": float(best_sim),
        "confidence": float(confidence)
    }

