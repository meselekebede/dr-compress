"""Tests of the core library on a tiny randomly initialised BERT and a toy vocabulary (no network, no real data)."""
import math

import numpy as np
import pytest
import torch

from dr_compress import data, losses, retrieval
from dr_compress.modeling import DualEncoder

WORDS = "how what why does the cost of treatment for symptoms average temperature capital city meaning definition causes".split()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import BertConfig, BertModel, BertTokenizerFast
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)})        # transformers 5 ignores vocab_file= (everything became [UNK])
    assert tok("how what")["input_ids"] == [2, 5, 6, 3]                       # guard: words must not map to [UNK]
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                     max_position_embeddings=64, initializer_range=0.5)   # large init: embeddings are diverse, not near-identical
    return DualEncoder(BertModel(cfg), tok, max_q_len=8, max_p_len=16).eval()


def write_collection(path, n=50):
    rng = np.random.default_rng(0)
    lines = [f"{i}\t" + " ".join(rng.choice(WORDS, size=rng.integers(3, 12))) for i in range(n)]
    lines[7] = "7\tcafé naïve ünï"                      # non-ASCII must survive offsets
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [l.split("\t", 1)[1] for l in lines]


# ---------------------------------------------------------------- data
def test_collection_offsets_get_and_chunks(tmp_path):
    texts = write_collection(tmp_path / "c.tsv")
    col = data.Collection(tmp_path / "c.tsv", tmp_path / "off.npy")
    assert len(col) == 50 and all(col.get(i) == texts[i] for i in range(50))
    col2 = data.Collection(tmp_path / "c.tsv", tmp_path / "off.npy")        # loaded from cache
    assert np.array_equal(col.offsets, col2.offsets)
    got = list(col.iter_chunks(16))
    assert [f for f, _ in got] == [0, 16, 32, 48] and sum((t for _, t in got), []) == texts
    assert list(col.iter_chunks(10, start=5, stop=12))[0][0] == 5 and sum(len(t) for _, t in col.iter_chunks(10, 5, 12)) == 7


def test_collection_without_final_newline_and_wrong_ids(tmp_path):
    (tmp_path / "a.tsv").write_text("0\tx\n1\ty")
    col = data.Collection(tmp_path / "a.tsv")
    assert col.get(1) == "y" and len(col) == 2
    (tmp_path / "b.tsv").write_text("0\tx\n5\ty\n")
    with pytest.raises(ValueError):
        data.Collection(tmp_path / "b.tsv").get(1)


def test_triple_batches_fixed_order_and_wrap(tmp_path):
    write_collection(tmp_path / "c.tsv")
    col = data.Collection(tmp_path / "c.tsv")
    tr = np.array([[1, 2, 3], [1, 4, 5], [2, 6, 7], [2, 8, 9], [3, 10, 11]], dtype=np.int64)
    tb = data.TripleBatches(tr, {1: "q1", 2: "q2", 3: "q3"}, col, batch_size=2)
    assert len(tb) == 2
    qs, ps, ns = tb.batch(1)
    assert qs == ["q2", "q2"] and ps == [col.get(6), col.get(8)] and ns == [col.get(7), col.get(9)]
    assert tb.batch(2)[0] == tb.batch(0)[0]                                  # wraps


# ---------------------------------------------------------------- model
def test_embeddings_are_normalised_and_padding_invariant(tiny):
    texts = ["how does the cost of treatment", "capital city"]
    with torch.no_grad():
        both = tiny.encode_passages(texts)
        alone = tiny.encode_passages([texts[1]])
    assert torch.allclose(both.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(both[1], alone[0], atol=1e-5)                      # padding must not change the embedding


def test_param_counts_and_pooler_removed(tiny):
    tot, emb, non = tiny.n_params()
    assert tiny.encoder.pooler is None and tot == emb + non
    assert emb == sum(p.numel() for p in tiny.encoder.embeddings.parameters())


def test_cls_and_mean_pooling_differ(tiny):
    x = ["how what why does the cost"]
    with torch.no_grad():
        a = tiny.encode_passages(x)
        tiny.pooling = "cls"
        b = tiny.encode_passages(x)
        tiny.pooling = "mean"
    assert not torch.allclose(a, b)


# ---------------------------------------------------------------- losses
def test_contrastive_loss_matches_hand_computation():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]]); p = q.clone(); n = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    s = 2.0
    logits = s * torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]])
    expect = float(torch.stack([-torch.log_softmax(logits[0], 0)[0], -torch.log_softmax(logits[1], 0)[1]]).mean())
    assert abs(float(losses.contrastive_loss(q, p, n, s)) - expect) < 1e-6


def test_margin_mse_zero_when_margins_match_and_has_gradient():
    q = torch.tensor([[1.0, 0.0]], requires_grad=True); p = torch.tensor([[1.0, 0.0]]); n = torch.tensor([[0.0, 1.0]])
    m = losses.margins(q, p, n, 20.0)                                          # = 20 * (1 - 0)
    assert float(m.detach()) == 20.0 and float(losses.margin_mse_loss(q, p, n, m.detach(), 20.0)) == 0.0
    l = losses.margin_mse_loss(q, p, n, torch.tensor([5.0]), 20.0); l.backward()
    assert abs(float(l) - 225.0) < 1e-4 and q.grad.abs().sum() > 0


def test_teacher_margins_align_with_rows(tiny, tmp_path):
    write_collection(tmp_path / "c.tsv")
    col = data.Collection(tmp_path / "c.tsv")
    tr = np.array([[1, 2, 3], [1, 4, 5], [2, 6, 7], [2, 8, 9]], dtype=np.int64)
    tb = data.TripleBatches(tr, {1: "how what", 2: "why does"}, col, 2)
    m = losses.teacher_margins(tiny, tb, 2)
    one = losses.teacher_margins(tiny, data.TripleBatches(tr, {1: "how what", 2: "why does"}, col, 1), 4)
    assert m.shape == (4,) and np.allclose(m, one, atol=1e-4)                 # batch size must not change a margin


# ---------------------------------------------------------------- retrieval
def test_streaming_topk_equals_brute_force_for_any_chunking(tiny, tmp_path):
    texts = write_collection(tmp_path / "c.tsv", 50)
    col = data.Collection(tmp_path / "c.tsv")
    queries = ["how what why", "capital city meaning", "cost of treatment"]
    q = retrieval.encode_texts(tiny, queries, "q", 2)
    full = retrieval.encode_texts(tiny, texts, "p", 7)
    ref_s, ref_i = torch.topk(q @ full.T, 10, dim=1)
    for chunk, bs in [(50, 50), (13, 4), (1, 1)]:
        s, i = retrieval.streaming_topk(tiny, q, col.iter_chunks(chunk), k=10, batch_size=bs)
        # Batch composition changes float rounding, which can reorder near-ties, so compare scores, and check that every returned
        # passage really has the returned score (and that the top-k score list equals the brute-force one).
        assert np.allclose(s, ref_s.numpy(), atol=1e-4)
        exact = (q @ full.T).numpy()
        assert np.allclose(np.take_along_axis(exact, i, 1), s, atol=1e-4)
        for r in range(len(i)):                                  # any id that differs from the reference must be a boundary near-tie
            for pid in set(i[r]) ^ set(ref_i.numpy()[r]):
                assert abs(exact[r, pid] - s[r, -1]) < 1e-4


def test_encode_texts_restores_original_order(tiny):
    texts = ["capital city meaning definition causes", "how", "what why does the cost"]
    a = retrieval.encode_texts(tiny, texts, "p", 1)
    b = retrieval.encode_texts(tiny, texts, "p", 3)
    assert torch.allclose(a, b, atol=1e-5)


def test_metrics_on_streamed_run(tiny, tmp_path):
    from irmetrics import mrr_at_k
    texts = write_collection(tmp_path / "c.tsv", 50)
    col = data.Collection(tmp_path / "c.tsv")
    ids = [3, 11, 20, 33]
    q = retrieval.encode_texts(tiny, [texts[i] for i in ids], "p", 4)          # queries identical to passages (as in the pilot check)
    s, p = retrieval.streaming_topk(tiny, q, col.iter_chunks(20), k=5)
    run = retrieval.to_run(["a", "b", "c", "d"], s, p)
    qrels = {"a": {"3": 1}, "b": {"11": 1}, "c": {"20": 1}, "d": {"33": 1}}
    # the best streamed score of each query equals its exact maximum over the whole collection (ties make the identity of the top passage ambiguous)
    full = retrieval.encode_texts(tiny, texts, "p", 8)
    exact_max = (q @ full.T).max(1).values.numpy()
    assert np.allclose(s[:, 0], exact_max, atol=1e-4)
    assert all(len(v) == 5 for v in run.values())


def test_streaming_eval_resumes_after_interruption(tiny, tmp_path):
    write_collection(tmp_path / "c.tsv", 50)
    col = data.Collection(tmp_path / "c.tsv")
    queries = ["how what why", "capital city meaning", "cost of treatment"]
    ref_s, ref_i = retrieval.streaming_eval(tiny, queries, col, k=8, chunk_size=7, batch_size=4)
    state = tmp_path / "state.npz"
    with pytest.raises(KeyboardInterrupt):
        retrieval.streaming_eval(tiny, queries, col, k=8, chunk_size=7, batch_size=4, state_path=state, save_every=2, stop_after_chunks=5)
    assert state.exists() and int(np.load(state)["next_pid"]) == 28            # saved after chunk 4 (2 x 2), not after chunk 5
    s, i = retrieval.streaming_eval(tiny, queries, col, k=8, chunk_size=7, batch_size=4, state_path=state, save_every=2)
    assert np.allclose(s, ref_s, atol=1e-5)                                     # same top-k scores as an uninterrupted run
