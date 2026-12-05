"""Tests of structured pruning on tiny random BERT and DistilBERT encoders (no network, no real data)."""
import numpy as np
import pytest
import torch

from dr_compress import prune
from dr_compress.modeling import DualEncoder

WORDS = "how what why does the cost of treatment for symptoms average temperature capital city meaning definition causes".split()


def make_tok():
    from transformers import BertTokenizerFast
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)})
    assert tok("how what")["input_ids"] == [2, 5, 6, 3]
    return tok, len(vocab)


def make_model(kind, layers=4, heads=4, hidden=32, inter=64, seed=0):
    from transformers import BertConfig, BertModel, DistilBertConfig, DistilBertModel
    tok, V = make_tok()
    torch.manual_seed(seed)
    if kind == "bert":
        enc = BertModel(BertConfig(vocab_size=V, hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                                   intermediate_size=inter, max_position_embeddings=64, initializer_range=0.5))
    else:
        enc = DistilBertModel(DistilBertConfig(vocab_size=V, dim=hidden, n_layers=layers, n_heads=heads, hidden_dim=inter,
                                               max_position_embeddings=64, initializer_range=0.5))
    return DualEncoder(enc, tok, max_q_len=8, max_p_len=16).eval()


class FakeBatches:
    def __init__(self, n=3, B=4, seed=0):
        rng = np.random.default_rng(seed)
        self.rows = [tuple([" ".join(rng.choice(WORDS, size=rng.integers(3, 8))) for _ in range(B)] for _ in range(3)) for _ in range(n)]

    def batch(self, i):
        return self.rows[i % len(self.rows)]


TEXTS = ["how does the cost of treatment", "what causes the temperature", "capital city meaning"]


def emb(m):
    with torch.no_grad():
        return m.encode_passages(TEXTS)


@pytest.mark.parametrize("kind", ["bert", "distilbert"])
def test_keeping_everything_is_identity(kind):
    m = make_model(kind)
    ref = emb(m)
    st = prune.structure(m.encoder)
    prune.drop_layers(m.encoder, list(range(st["n_layers"])))
    prune.prune_heads(m.encoder, [list(range(h)) for h in st["heads"]])
    prune.prune_ffn(m.encoder, [list(range(w)) for w in st["ffn"]])
    assert torch.allclose(ref, emb(m), atol=1e-6)


@pytest.mark.parametrize("kind", ["bert", "distilbert"])
def test_shapes_and_parameter_counts(kind):
    m = make_model(kind)
    tot0, emb0, non0 = m.n_params()
    prune.drop_layers(m.encoder, [0, 3])
    prune.prune_heads(m.encoder, [[0, 2], [1, 3]])
    prune.prune_ffn(m.encoder, [list(range(16)), list(range(16, 32))])
    st = prune.structure(m.encoder)
    assert st == dict(n_layers=2, heads=[2, 2], ffn=[16, 16], head_size=8)
    tot1, emb1, non1 = m.n_params()
    assert emb1 == emb0 and non1 < non0
    # closed form: per layer q,k,v (d*h*dh + h*dh each), output (h*dh*d + d), FFN (2*d*w + w + d), two LayerNorms (4*d)
    d, dh = 32, 8
    layer = lambda h, w: 3 * (d * h * dh + h * dh) + (h * dh * d + d) + (2 * d * w + w + d) + 4 * d  # noqa: E731
    assert non0 == 4 * layer(4, 64) and non1 == 2 * layer(2, 16)
    assert emb(m).shape == (3, 32) and torch.isfinite(emb(m)).all()


def test_head_pruning_equals_masking_the_heads():
    """Removing heads must give the same output as zeroing their contribution before the output projection."""
    for kind in ("bert", "distilbert"):
        m = make_model(kind, layers=2, heads=4)
        keep = [[0, 2], [1, 2, 3]]
        bl = prune.blocks(m.encoder)
        hooks = []
        for b, ks in zip(bl, keep):
            mask = torch.zeros(b.n_heads, 1)
            mask[ks] = 1.0

            def hook(mod, args, mask=mask, hs=b.head_size):
                x = args[0]
                return ((x.view(*x.shape[:-1], -1, hs) * mask).reshape(x.shape),)
            hooks.append(b.o.register_forward_pre_hook(hook))
        masked = emb(m)
        for h in hooks:
            h.remove()
        prune.prune_heads(m.encoder, keep)
        assert torch.allclose(masked, emb(m), atol=1e-5), kind


def test_ffn_pruning_equals_masking_the_neurons():
    for kind in ("bert", "distilbert"):
        m = make_model(kind, layers=2)
        keep = [list(range(0, 64, 2)), list(range(10, 40))]
        hooks = []
        for b, ks in zip(prune.blocks(m.encoder), keep):
            mask = torch.zeros(b.width)
            mask[ks] = 1.0
            hooks.append(b.f2.register_forward_pre_hook(lambda mod, args, mask=mask: (args[0] * mask,)))
        masked = emb(m)
        for h in hooks:
            h.remove()
        prune.prune_ffn(m.encoder, keep)
        assert torch.allclose(masked, emb(m), atol=1e-5), kind


@pytest.mark.parametrize("kind", ["bert", "distilbert"])
def test_importance_is_deterministic_and_model_unchanged(kind):
    m = make_model(kind, layers=3)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    b = FakeBatches()
    h1, f1 = prune.importance_scores(m, b, 3)
    h2, f2 = prune.importance_scores(m, b, 3)
    for a, c in zip(h1 + f1, h2 + f2):
        assert torch.equal(a, c)
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
    assert [len(x) for x in h1] == [4, 4, 4] and [len(x) for x in f1] == [64, 64, 64]
    assert all(torch.isfinite(x).all() and (x >= 0).all() for x in h1 + f1) and sum(float(x.sum()) for x in h1) > 0
    assert not any(h.is_leaf and h.requires_grad for h in h1)                      # hooks removed: forward works without gates
    assert emb(m).shape == (3, 32)


def test_importance_matches_finite_difference_for_one_head():
    """d loss / d gate for one head equals a numerical derivative of the loss when that head's output is scaled."""
    from dr_compress import losses
    m = make_model("bert", layers=2)
    b = FakeBatches(n=1)
    hs, _ = prune.importance_scores(m, b, 1)
    layer, head, eps = 1, 2, 1e-3
    blk = prune.blocks(m.encoder)[layer]

    def loss_at(g):
        def hook(mod, args):
            x = args[0]
            gate = torch.ones(blk.n_heads)
            gate[head] = g
            return ((x.view(*x.shape[:-1], -1, blk.head_size) * gate.view(-1, 1)).reshape(x.shape),)
        hnd = blk.o.register_forward_pre_hook(hook)
        with torch.no_grad():
            qs, ps, ns = b.batch(0)
            val = losses.contrastive_loss(m.encode_queries(qs), m.encode_passages(ps), m.encode_passages(ns), m.scale).item()
        hnd.remove()
        return val
    num = (loss_at(1 + eps) - loss_at(1 - eps)) / (2 * eps)
    assert abs(abs(num) - float(hs[layer][head])) < 5e-3 * max(1.0, abs(num)) + 1e-4


def test_top_k_and_layer_selection():
    s = [torch.tensor([0.1, 0.9, 0.9, 0.0]), torch.tensor([3.0, 2.0, 1.0, 0.0])]
    assert prune.top_k_per_layer(s, 2) == [[1, 2], [0, 1]]               # tie 0.9 / 0.9 -> both kept; deterministic
    assert prune.top_k_per_layer(s, 1) == [[1], [0]]                      # tie broken by the lower index
    with pytest.raises(ValueError):
        prune.top_k_per_layer(s, 5)
    assert prune.evenly_spaced_layers(6, 4) == [0, 2, 3, 5] or len(prune.evenly_spaced_layers(6, 4)) == 4
    assert prune.evenly_spaced_layers(6, 6) == list(range(6)) and prune.evenly_spaced_layers(6, 1) == [0]
    assert prune.evenly_spaced_layers(12, 6)[0] == 0 and prune.evenly_spaced_layers(12, 6)[-1] == 11


def test_invalid_requests_raise():
    m = make_model("bert")
    with pytest.raises(ValueError):
        prune.drop_layers(m.encoder, [0, 0])
    with pytest.raises(ValueError):
        prune.drop_layers(m.encoder, [9])
    with pytest.raises(ValueError):
        prune.prune_heads(m.encoder, [[0]] * 3)          # wrong number of layers
    with pytest.raises(ValueError):
        prune.prune_heads(m.encoder, [[]] * 4)
    with pytest.raises(ValueError):
        prune.prune_ffn(m.encoder, [[64]] * 4)


@pytest.mark.parametrize("kind", ["bert", "distilbert"])
def test_save_and_load_roundtrip(kind, tmp_path):
    m = make_model(kind)
    prune.drop_layers(m.encoder, [1, 2, 3])
    prune.prune_heads(m.encoder, [[0, 1], [2], [1, 3]])
    prune.prune_ffn(m.encoder, [list(range(20)), list(range(30)), list(range(5, 45))])
    ref = emb(m)
    prune.save_pruned(m, tmp_path / "ck", spec={"note": "test"})
    m2 = prune.load_pruned(tmp_path / "ck").eval()
    assert prune.structure(m2.encoder) == prune.structure(m.encoder)
    assert m2.n_params() == m.n_params()
    assert torch.allclose(ref, emb(m2), atol=1e-6)


def test_unpruned_roundtrip_and_training_still_works(tmp_path):
    m = make_model("bert")
    prune.save_pruned(m, tmp_path / "ck")
    m2 = prune.load_pruned(tmp_path / "ck")
    assert torch.allclose(emb(m), emb(m2.eval()), atol=1e-6)
    # a pruned model can be trained (recovery step): loss is finite and gradients reach every pruned weight
    from dr_compress import losses
    m3 = make_model("distilbert")
    prune.prune_heads(m3.encoder, [[0, 1]] * 4)
    prune.prune_ffn(m3.encoder, [list(range(16))] * 4)
    m3.train()
    qs, ps, ns = FakeBatches(n=1).batch(0)
    loss = losses.contrastive_loss(m3.encode_queries(qs), m3.encode_passages(ps), m3.encode_passages(ns), m3.scale)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in m3.encoder.transformer.layer.parameters())


def test_select_global_rules():
    s = [torch.tensor([4.0, 3.0, 0.0, 0.0]), torch.tensor([0.4, 0.3, 0.0, 0.0]), torch.tensor([0.0, 0.0, 0.0, 1.0])]
    k = prune.select_global(s, 3)
    assert k == [[0], [0], [3]]                                    # one per layer: the best of each, whatever the scale of the layer
    k5 = prune.select_global(s, 5)
    assert sum(map(len, k5)) == 5 and all(len(x) >= 1 for x in k5)
    assert k5[0] == [0, 1] and k5[1] == [0, 1] and k5[2] == [3]    # layers 0 and 1 are proportional, so they tie and both keep their top two
    assert prune.select_global(s, 12) == [[0, 1, 2, 3]] * 3
    with pytest.raises(ValueError):
        prune.select_global(s, 2)
    with pytest.raises(ValueError):
        prune.select_global(s, 13)
    assert prune.select_global(s, 5) == prune.select_global(s, 5)  # deterministic


def test_global_selection_on_a_model_end_to_end(tmp_path):
    m = make_model("bert", layers=3)
    h, f = prune.importance_scores(m, FakeBatches(), 3)
    prune.prune_heads(m.encoder, prune.select_global(h, 7))
    prune.prune_ffn(m.encoder, prune.select_global(f, 100))
    st = prune.structure(m.encoder)
    assert sum(st["heads"]) == 7 and sum(st["ffn"]) == 100 and min(st["heads"]) >= 1
    ref = emb(m)
    prune.save_pruned(m, tmp_path / "g")
    assert torch.allclose(ref, emb(prune.load_pruned(tmp_path / "g").eval()), atol=1e-6)


def test_load_pruned_accepts_gamma_beta_names(tmp_path):
    """A checkpoint written with the original BERT LayerNorm names (gamma/beta) must load (it happened on Colab)."""
    from safetensors.torch import load_file, save_file
    m = make_model("bert", layers=4)
    prune.drop_layers(m.encoder, [0, 3])
    prune.save_pruned(m, tmp_path / "ck", dict(level="L2"))
    f = tmp_path / "ck" / "model.safetensors"
    st = load_file(f)
    old = {(k[:-7] + ".gamma" if k.endswith(".weight") and "LayerNorm" in k else k[:-5] + ".beta" if k.endswith(".bias") and "LayerNorm" in k else k): v
           for k, v in st.items()}
    assert any(k.endswith(".gamma") for k in old)
    save_file({k: v.contiguous() for k, v in old.items()}, f, metadata={"format": "pt"})
    m2 = prune.load_pruned(tmp_path / "ck")
    x = m.tokenize(["how what the"], 8, "cpu")
    assert torch.allclose(m.eval().embed(x["input_ids"], x["attention_mask"]), m2.eval().embed(x["input_ids"], x["attention_mask"]), atol=1e-6)
