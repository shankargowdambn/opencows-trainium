import torch
import torch.nn as nn

class ArcFace(nn.Module):
    def __init__(self, in_features, out_features, s=64.0, m=0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s = s
        self.m = m

    def forward(self, embeddings, labels):
        emb = nn.functional.normalize(embeddings)
        W = nn.functional.normalize(self.weight)
        cosine = torch.matmul(emb, W.t())
        theta = torch.acos(torch.clamp(cosine, -1 + 1e-7, 1 - 1e-7))
        target = torch.cos(theta + self.m)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1)
        logits = cosine * (1 - one_hot) + target * one_hot
        return logits * self.s
