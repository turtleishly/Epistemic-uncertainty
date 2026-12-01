"""Scoring a direction against labels / behaviour, and comparing directions."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def project(resid: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """resid [n, L, d] onto per-layer unit directions dirs [L, d] -> scores [n, L]."""
    return torch.einsum("nld,ld->nl", resid, dirs)


def auroc_per_layer(scores: torch.Tensor, labels) -> np.ndarray:
    """AUROC of each layer's score column against binary labels. 0.5 = chance."""
    y = np.asarray(labels)
    return np.array([roc_auc_score(y, scores[:, j].numpy()) for j in range(scores.shape[1])])


def spearman_per_layer(scores: torch.Tensor, target) -> np.ndarray:
    """Rank correlation of each layer's score with a continuous target (e.g. p(<tool_call>))."""
    t = np.asarray(target).argsort().argsort()
    out = []
    for j in range(scores.shape[1]):
        s = scores[:, j].numpy().argsort().argsort()
        out.append(np.corrcoef(s, t)[0, 1])
    return np.array(out)


def cosine_matrix(a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    """Pairwise cosine similarity between rows of a [n, d] and b [m, d] (default b = a)."""
    b = a if b is None else b
    a = a / a.norm(dim=-1, keepdim=True)
    b = b / b.norm(dim=-1, keepdim=True)
    return a @ b.T
