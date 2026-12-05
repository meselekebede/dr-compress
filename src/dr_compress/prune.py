"""Structured pruning of a BERT-style or DistilBERT encoder (Chapter 3, "Pruning method").

Three operations, each of which physically shrinks the weight matrices (so the model is smaller and, on a dense CPU
runtime, can be faster; zeroing weights would do neither):

* ``drop_layers``  - keep a subset of the transformer layers (depth).
* ``prune_heads``  - keep a subset of the attention heads of every layer.
* ``prune_ffn``    - keep a subset of the intermediate (feed-forward) neurons of every layer.

Importance of heads and neurons is the first-order sensitivity of the training loss to a multiplicative gate on the
unit (Michel et al., 2019, for heads; the same quantity for neurons): score = mean over batches of |d loss / d gate|,
with all gates at 1.  The batch-wise absolute value is an approximation of the per-example expectation in the paper
and is stated as such in the thesis.

Selection: ``select_global`` (layer-normalised scores, one global ranking, at least one unit per layer; the rule written in
Chapter 3) gives layers of different widths, which ``save_pruned`` / ``load_pruned`` support; ``top_k_per_layer`` (the same
number of units in every layer) is an alternative with a regular shape.  Which one is used for the final runs is decided in the
experiment config and is PROVISIONAL.  Tested on a tiny random BERT and DistilBERT (tests/test_prune.py); not yet run on the
real students.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from . import losses


# ----------------------------------------------------------------------------- architecture adapter
@dataclass
class Block:
    """The modules of one transformer layer that pruning touches."""
    attn: nn.Module        # module that holds the head count / head size attributes
    q: nn.Linear
    k: nn.Linear
    v: nn.Linear
    o: nn.Linear           # attention output projection (its input is the concatenation of the heads)
    f1: nn.Linear          # FFN up-projection
    f2: nn.Linear          # FFN down-projection (its input is the intermediate activation)

    @property
    def head_size(self) -> int:
        return self.attn.attention_head_size

    @property
    def n_heads(self) -> int:
        return self.q.out_features // self.head_size

    @property
    def width(self) -> int:
        return self.f1.out_features


def _kind(encoder) -> str:
    if hasattr(encoder, "encoder") and hasattr(encoder.encoder, "layer"):
        return "bert"
    if hasattr(encoder, "transformer") and hasattr(encoder.transformer, "layer"):
        return "distilbert"
    raise ValueError(f"unsupported encoder type {type(encoder).__name__}")


def layer_list(encoder) -> nn.ModuleList:
    return encoder.encoder.layer if _kind(encoder) == "bert" else encoder.transformer.layer


def blocks(encoder) -> list[Block]:
    out = []
    for lay in layer_list(encoder):
        if _kind(encoder) == "bert":
            sa = lay.attention.self
            out.append(Block(sa, sa.query, sa.key, sa.value, lay.attention.output.dense, lay.intermediate.dense, lay.output.dense))
        else:
            a = lay.attention
            out.append(Block(a, a.q_lin, a.k_lin, a.v_lin, a.out_lin, lay.ffn.lin1, lay.ffn.lin2))
    return out


def _set_depth_config(encoder, n: int) -> None:
    cfg = encoder.config
    if _kind(encoder) == "bert":
        cfg.num_hidden_layers = n
    else:
        cfg.n_layers = n
        encoder.transformer.n_layers = n


def _slice_linear_out(lin: nn.Linear, idx: torch.Tensor) -> nn.Linear:
    new = nn.Linear(lin.in_features, len(idx), bias=lin.bias is not None).to(lin.weight.device, lin.weight.dtype)
    with torch.no_grad():
        new.weight.copy_(lin.weight[idx])
        if lin.bias is not None:
            new.bias.copy_(lin.bias[idx])
    return new


def _slice_linear_in(lin: nn.Linear, idx: torch.Tensor) -> nn.Linear:
    new = nn.Linear(len(idx), lin.out_features, bias=lin.bias is not None).to(lin.weight.device, lin.weight.dtype)
    with torch.no_grad():
        new.weight.copy_(lin.weight[:, idx])
        if lin.bias is not None:
            new.bias.copy_(lin.bias)
    return new


def _owner(encoder, layer_index: int, name: str):
    """(parent module, attribute name) of the named linear in layer ``layer_index``."""
    lay = layer_list(encoder)[layer_index]
    if _kind(encoder) == "bert":
        table = {"q": (lay.attention.self, "query"), "k": (lay.attention.self, "key"), "v": (lay.attention.self, "value"),
                 "o": (lay.attention.output, "dense"), "f1": (lay.intermediate, "dense"), "f2": (lay.output, "dense")}
    else:
        table = {"q": (lay.attention, "q_lin"), "k": (lay.attention, "k_lin"), "v": (lay.attention, "v_lin"),
                 "o": (lay.attention, "out_lin"), "f1": (lay.ffn, "lin1"), "f2": (lay.ffn, "lin2")}
    return table[name]


# ----------------------------------------------------------------------------- structural operations
def drop_layers(encoder, keep: list[int]) -> None:
    """Keep only the layers whose indices are in ``keep`` (in the given order)."""
    n = len(layer_list(encoder))
    if not keep or sorted(set(keep)) != sorted(keep) or min(keep) < 0 or max(keep) >= n:
        raise ValueError(f"invalid layer selection {keep} for {n} layers")
    lays = nn.ModuleList([layer_list(encoder)[i] for i in keep])
    if _kind(encoder) == "bert":
        encoder.encoder.layer = lays
    else:
        encoder.transformer.layer = lays
    _set_depth_config(encoder, len(keep))
    for new_i, lay in enumerate(lays):                      # keep any layer_idx attribute consistent (used only by caches)
        for m in lay.modules():
            if hasattr(m, "layer_idx"):
                m.layer_idx = new_i


def prune_heads(encoder, keep: list[list[int]]) -> None:
    """keep[l] = indices of the heads kept in layer l (at least one per layer)."""
    bl = blocks(encoder)
    if len(keep) != len(bl):
        raise ValueError("one head list per layer is required")
    for l, (b, heads) in enumerate(zip(bl, keep)):
        heads = sorted(set(int(h) for h in heads))
        if not heads or heads[0] < 0 or heads[-1] >= b.n_heads:
            raise ValueError(f"layer {l}: invalid heads {heads} (has {b.n_heads})")
        hs = b.head_size
        rows = torch.cat([torch.arange(h * hs, (h + 1) * hs) for h in heads])
        for name in ("q", "k", "v"):
            parent, attr = _owner(encoder, l, name)
            setattr(parent, attr, _slice_linear_out(getattr(parent, attr), rows))
        parent, attr = _owner(encoder, l, "o")
        setattr(parent, attr, _slice_linear_in(getattr(parent, attr), rows))
        a = blocks(encoder)[l].attn
        for attr_name in ("num_attention_heads", "n_heads"):          # bookkeeping only; forward() infers the count from the shapes
            if hasattr(a, attr_name):
                setattr(a, attr_name, len(heads))
        if hasattr(a, "all_head_size"):
            a.all_head_size = len(heads) * hs


def prune_ffn(encoder, keep: list[list[int]]) -> None:
    """keep[l] = indices of the intermediate neurons kept in layer l (at least one per layer)."""
    bl = blocks(encoder)
    if len(keep) != len(bl):
        raise ValueError("one neuron list per layer is required")
    for l, (b, idx) in enumerate(zip(bl, keep)):
        idx = sorted(set(int(i) for i in idx))
        if not idx or idx[0] < 0 or idx[-1] >= b.width:
            raise ValueError(f"layer {l}: invalid neuron indices (width {b.width})")
        t = torch.tensor(idx)
        parent, attr = _owner(encoder, l, "f1")
        setattr(parent, attr, _slice_linear_out(getattr(parent, attr), t))
        parent, attr = _owner(encoder, l, "f2")
        setattr(parent, attr, _slice_linear_in(getattr(parent, attr), t))


# ----------------------------------------------------------------------------- importance
def importance_scores(model, batches, n_batches: int, device=None):
    """First-order sensitivity of the contrastive loss to head gates and FFN-neuron gates.

    ``model`` is a DualEncoder; ``batches`` has ``batch(i) -> (queries, positives, negatives)`` (a TripleBatches).
    Returns (heads: list of float tensors [H_l], ffn: list of float tensors [I_l]).  The model is left unchanged and in
    eval mode (no dropout), so the scores are deterministic for fixed data.
    """
    device = device or next(model.parameters()).device
    model.eval()
    enc = model.encoder
    bl = blocks(enc)
    head_gate = [torch.ones(b.n_heads, device=device, requires_grad=True) for b in bl]
    ffn_gate = [torch.ones(b.width, device=device, requires_grad=True) for b in bl]
    handles = []
    for b, hg, fg in zip(bl, head_gate, ffn_gate):
        def head_hook(mod, args, hg=hg, hs=b.head_size):
            x = args[0]
            return (x.view(*x.shape[:-1], -1, hs) * hg.view(-1, 1)).reshape(x.shape),

        def ffn_hook(mod, args, fg=fg):
            return (args[0] * fg,)
        handles.append(b.o.register_forward_pre_hook(head_hook))
        handles.append(b.f2.register_forward_pre_hook(ffn_hook))
    h_acc = [torch.zeros_like(g) for g in head_gate]
    f_acc = [torch.zeros_like(g) for g in ffn_gate]
    try:
        for i in range(n_batches):
            qs, ps, ns = batches.batch(i)
            q, p, n = (model.encode_queries(qs), model.encode_passages(ps), model.encode_passages(ns))
            for g in head_gate + ffn_gate:
                g.grad = None
            losses.contrastive_loss(q, p, n, model.scale).backward()
            for a, g in zip(h_acc, head_gate):
                a += g.grad.abs().detach()
            for a, g in zip(f_acc, ffn_gate):
                a += g.grad.abs().detach()
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)
    return [a.cpu() / n_batches for a in h_acc], [a.cpu() / n_batches for a in f_acc]


def top_k_per_layer(scores: list[torch.Tensor], k: int) -> list[list[int]]:
    """Indices of the k highest scores in every layer (ties broken by the lower index, so the result is deterministic)."""
    out = []
    for s in scores:
        if not 1 <= k <= len(s):
            raise ValueError(f"k={k} not in [1, {len(s)}]")
        order = sorted(range(len(s)), key=lambda i: (-float(s[i]), i))
        out.append(sorted(order[:k]))
    return out


def select_global(scores: list[torch.Tensor], keep_total: int) -> list[list[int]]:
    """Global ranking as in Michel et al.: scores are divided by the l2 norm of their layer so that layers are comparable, then the
    ``keep_total`` highest units over all layers are kept, with at least one unit per layer (the best one of each layer is kept
    first, so a layer cannot disappear).  Ties are broken by (layer, index), so the result is deterministic."""
    L = len(scores)
    if not L <= keep_total <= sum(len(x) for x in scores):
        raise ValueError(f"keep_total={keep_total} must be in [{L}, {sum(len(x) for x in scores)}]")
    norm = [x / x.norm().clamp(min=1e-12) for x in scores]
    keep = [set() for _ in range(L)]
    for l, x in enumerate(norm):
        keep[l].add(min(range(len(x)), key=lambda i: (-float(x[i]), i)))
    rest = sorted(((-float(x[i]), l, i) for l, x in enumerate(norm) for i in range(len(x)) if i not in keep[l]))
    for _, l, i in rest[:keep_total - L]:
        keep[l].add(i)
    return [sorted(k) for k in keep]


def evenly_spaced_layers(n: int, k: int) -> list[int]:
    """k layer indices spread over n layers, always including the first and (for k > 1) the last."""
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n")
    if k == 1:
        return [0]
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)}) if k < n else list(range(n))


# ----------------------------------------------------------------------------- bookkeeping
def structure(encoder) -> dict:
    """Heads and FFN width per layer, for logs and for saving."""
    bl = blocks(encoder)
    return dict(n_layers=len(bl), heads=[b.n_heads for b in bl], ffn=[b.width for b in bl], head_size=bl[0].head_size)


def save_pruned(model, directory, spec: dict | None = None) -> None:
    """Save a (possibly pruned) DualEncoder.  HF's from_pretrained cannot rebuild a pruned shape, so the structure is stored in
    ``prune_spec.json`` and ``load_pruned`` re-creates it."""
    from .modeling import save_dual_encoder
    save_dual_encoder(model, directory)
    d = Path(directory)
    (d / "prune_spec.json").write_text(json.dumps(dict(structure=structure(model.encoder), **(spec or {}))), encoding="utf-8")


def load_pruned(directory, **override):
    """Inverse of ``save_pruned`` (also loads an unpruned checkpoint)."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from .modeling import DualEncoder
    d = Path(directory)
    kw = json.loads((d / "dual_encoder.json").read_text(encoding="utf-8")) if (d / "dual_encoder.json").exists() else {}
    kw.update(override)
    cfg = AutoConfig.from_pretrained(d)
    enc = AutoModel.from_config(cfg)
    if getattr(enc, "pooler", None) is not None:
        enc.pooler = None
    st = json.loads((d / "prune_spec.json").read_text(encoding="utf-8"))["structure"]
    prune_heads(enc, [list(range(h)) for h in st["heads"]])       # shapes only; the saved weights overwrite the values
    prune_ffn(enc, [list(range(w)) for w in st["ffn"]])
    enc.load_state_dict(normalise_keys(load_file(d / "model.safetensors")), strict=True)
    return DualEncoder(enc, AutoTokenizer.from_pretrained(d), **kw)


def normalise_keys(state: dict) -> dict:
    """Some transformers versions write the original BERT names for LayerNorm (``gamma``/``beta``) when saving; the modules use
    ``weight``/``bias``. Map the old names to the new ones so that both kinds of file load (found on Colab, 5 Dec 2026)."""
    out = {}
    for k, v in state.items():
        if k.endswith(".gamma"):
            k = k[:-6] + ".weight"
        elif k.endswith(".beta"):
            k = k[:-5] + ".bias"
        out[k] = v
    return out
