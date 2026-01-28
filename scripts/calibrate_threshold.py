import torch, numpy as np
from sklearn.metrics import roc_curve

def calibrate(embs, labels):
    sims, y = [], []
    for i in range(len(embs)):
        for j in range(i+1, len(embs)):
            sims.append(torch.cosine_similarity(embs[i], embs[j], dim=0).item())
            y.append(int(labels[i] == labels[j]))
    fpr, tpr, thr = roc_curve(y, sims)
    # sklearn may include an initial threshold of +inf; return the first finite
    # threshold that meets the target FPR constraint.
    ok = np.where((fpr <= 0.01) & np.isfinite(thr))[0]
    if len(ok) == 0:
        # Fallback: best available finite threshold.
        finite = np.where(np.isfinite(thr))[0]
        if len(finite) == 0:
            return 0.0
        return float(thr[finite[-1]])
    return float(thr[ok[0]])
