"""Training objectives (Chapter 3): contrastive in-batch cross-entropy with one hard negative per query, and Margin-MSE
score distillation from a stored teacher margin. Scores are scale * cosine for teacher and student alike."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def contrastive_loss(q, p, n, scale: float):
    """q, p, n: (B, D) embeddings. Candidates for query i: all B positives and all B hard negatives; target is p[i]."""
    logits = scale * (q @ torch.cat([p, n]).T)
    return F.cross_entropy(logits, torch.arange(q.shape[0], device=q.device))


def margins(q, p, n, scale: float):
    """Score margin s(q,p+) - s(q,p-) per example."""
    return scale * ((q * p).sum(-1) - (q * n).sum(-1))


def margin_mse_loss(q, p, n, teacher_margin, scale: float):
    return F.mse_loss(margins(q, p, n, scale), teacher_margin.to(q.dtype))


@torch.inference_mode()
def teacher_margins(model, batches, n_batches: int, device=None):
    """Teacher margins for batches 0..n_batches-1 of a TripleBatches object, as one float32 array aligned with its rows."""
    import numpy as np
    model.eval()
    out = []
    for i in range(n_batches):
        qs, ps, ns = batches.batch(i)
        out.append(margins(model.encode_queries(qs), model.encode_passages(ps), model.encode_passages(ns), model.scale).cpu().numpy())
    return np.concatenate(out).astype("float32")
