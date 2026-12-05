"""Dual encoder: one shared transformer encodes queries and passages; pooled, L2-normalised embeddings; score = scale * cosine.

PROVISIONAL choices (to be fixed once in configs/ after the development-subset runs, Chapter 3 "Training and optimisation"):
mean pooling, normalised embeddings, scale 20, max lengths 32 (query) and 128 (passage). The pilot cost benchmark used the same.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DualEncoder(nn.Module):
    def __init__(self, encoder: nn.Module, tokenizer, pooling: str = "mean", normalize: bool = True, scale: float = 20.0,
                 max_q_len: int = 32, max_p_len: int = 128):
        super().__init__()
        assert pooling in ("mean", "cls")
        if getattr(encoder, "pooler", None) is not None:     # unused by this encoder; excluded from parameter counts
            encoder.pooler = None
        self.encoder, self.tok = encoder, tokenizer
        self.pooling, self.normalize, self.scale = pooling, normalize, scale
        self.max_q_len, self.max_p_len = max_q_len, max_p_len

    @classmethod
    def from_pretrained(cls, name: str, **kw):
        from transformers import AutoModel, AutoTokenizer
        return cls(AutoModel.from_pretrained(name), AutoTokenizer.from_pretrained(name), **kw)

    def embed(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "cls":
            v = h[:, 0]
        else:
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        v = v.float()
        return F.normalize(v, dim=-1) if self.normalize else v

    def tokenize(self, texts, max_len, device):
        return self.tok(list(texts), padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)

    def encode_queries(self, texts):
        e = self.tokenize(texts, self.max_q_len, next(self.parameters()).device)
        return self.embed(e["input_ids"], e["attention_mask"])

    def encode_passages(self, texts):
        e = self.tokenize(texts, self.max_p_len, next(self.parameters()).device)
        return self.embed(e["input_ids"], e["attention_mask"])

    def n_params(self):
        """(total, embedding, non-embedding) following the pilot's definition (embeddings sub-module)."""
        tot = sum(p.numel() for p in self.encoder.parameters())
        emb = sum(p.numel() for p in self.encoder.embeddings.parameters())
        return tot, emb, tot - emb


def save_dual_encoder(model: DualEncoder, directory) -> None:
    """Weights + tokenizer + the pooling/length settings, so a checkpoint can be evaluated or pruned without the training code."""
    import json
    from pathlib import Path
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(d, safe_serialization=True)
    model.tok.save_pretrained(d)
    (d / "dual_encoder.json").write_text(json.dumps(dict(pooling=model.pooling, normalize=model.normalize, scale=model.scale,
                                                         max_q_len=model.max_q_len, max_p_len=model.max_p_len)), encoding="utf-8")


def load_dual_encoder(directory, **override) -> DualEncoder:
    import json
    from pathlib import Path
    from transformers import AutoModel, AutoTokenizer
    d = Path(directory)
    kw = json.loads((d / "dual_encoder.json").read_text(encoding="utf-8")) if (d / "dual_encoder.json").exists() else {}
    kw.update(override)
    return DualEncoder(AutoModel.from_pretrained(d), AutoTokenizer.from_pretrained(d), **kw)
