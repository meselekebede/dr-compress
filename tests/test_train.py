"""Training-loop tests on a tiny random BERT, a toy vocabulary and synthetic triples (CPU, no network)."""
import copy
import json

import numpy as np
import pytest
import torch

from dr_compress import data, losses
from dr_compress.modeling import DualEncoder, load_dual_encoder, save_dual_encoder
from dr_compress.train import TrainConfig, train

WORDS = "how what why does the cost of treatment for symptoms average temperature capital city meaning definition causes".split()


def tiny_model(tmp_path, dropout=0.1, seed=0):
    from transformers import BertConfig, BertModel, BertTokenizerFast
    tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS)})
    assert tok("how what")["input_ids"] == [2, 5, 6, 3]                       # guard: transformers 5 ignores vocab_file= (all [UNK])
    torch.manual_seed(seed)
    cfg = BertConfig(vocab_size=5 + len(WORDS), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                     max_position_embeddings=64, hidden_dropout_prob=dropout, attention_probs_dropout_prob=dropout, initializer_range=0.3)
    return DualEncoder(BertModel(cfg), tok, max_q_len=8, max_p_len=12)


def toy_batches(tmp_path, n_rows=48, B=8):
    """Query i is a phrase; its positive passage repeats the phrase; the negative is another query's phrase."""
    rng = np.random.default_rng(0)
    phrases = [" ".join(rng.choice(WORDS, 4)) for _ in range(n_rows)]
    (tmp_path / "c.tsv").write_text("".join(f"{i}\t{ph}\n" for i, ph in enumerate(phrases)))
    col = data.Collection(tmp_path / "c.tsv")
    queries = dict(enumerate(phrases))
    rows = np.array([[i, i, (i + 7) % n_rows] for i in range(n_rows)], dtype=np.int64)
    return data.TripleBatches(rows, queries, col, B)


def cfg(tmp_path, **kw):
    base = dict(out_dir=str(tmp_path / "run"), start_step=0, end_step=12, batch_size=8, lr=1e-3, warmup_steps=2, fp16=False,
                resume_every=6, log_every=1, seed=1)
    base.update(kw)
    return TrainConfig(**base)


def test_loss_decreases(tmp_path):
    m = tiny_model(tmp_path)
    b = toy_batches(tmp_path)
    s = train(m, cfg(tmp_path, end_step=120, log_every=20, lr=3e-3, resume_every=1000), b, device=torch.device("cpu"), log=lambda *_: None)
    recs = [json.loads(l) for l in (tmp_path / "run" / "log.jsonl").read_text().splitlines() if '"loss"' in l]
    assert recs[-1]["loss"] < 0.5 * recs[0]["loss"], recs
    assert s["params_total"] == s["params_embedding"] + s["params_non_embedding"] and (tmp_path / "run" / "train_summary.json").exists()


def test_resume_after_interruption_equals_uninterrupted(tmp_path):
    b = toy_batches(tmp_path)
    ref = tiny_model(tmp_path)                                                   # same initial weights as the others (seed 0)
    train(ref, cfg(tmp_path, out_dir=str(tmp_path / "ref")), b, device=torch.device("cpu"), log=lambda *_: None)
    m = tiny_model(tmp_path)
    c = cfg(tmp_path)

    def boom(rec):
        if isinstance(rec, dict) and rec.get("step") == 8:
            raise RuntimeError("session disconnected")
    with pytest.raises(RuntimeError):
        train(m, c, b, device=torch.device("cpu"), log=boom)
    assert (tmp_path / "run" / "resume.pt").exists()
    m2 = tiny_model(tmp_path)                                                    # fresh process: weights restored from resume.pt
    train(m2, c, b, device=torch.device("cpu"), log=lambda *_: None)
    for (n1, p1), (n2, p2) in zip(ref.state_dict().items(), m2.state_dict().items()):
        assert torch.allclose(p1, p2, atol=1e-6), n1                            # includes dropout: RNG state was restored


def test_checkpoint_at_half_and_reload(tmp_path):
    m = tiny_model(tmp_path)
    b = toy_batches(tmp_path)
    train(m, cfg(tmp_path, save_steps=(6,)), b, device=torch.device("cpu"), log=lambda *_: None)
    assert (tmp_path / "run" / "model_step6" / "dual_encoder.json").exists() and (tmp_path / "run" / "model_step12").exists()
    r = load_dual_encoder(tmp_path / "run" / "model_step12").eval()
    m.eval()
    with torch.no_grad():
        assert torch.allclose(r.encode_passages(["how what why"]), m.encode_passages(["how what why"]), atol=1e-5)


def test_second_phase_continues_the_stream_with_its_own_warmup(tmp_path):
    m = tiny_model(tmp_path)
    b = toy_batches(tmp_path)
    train(m, cfg(tmp_path, start_step=6, end_step=9, warmup_steps=4, lr=1.0e-3, resume_every=1000), b, device=torch.device("cpu"), log=lambda *_: None)
    recs = [json.loads(l) for l in (tmp_path / "run" / "log.jsonl").read_text().splitlines() if '"lr"' in l]
    assert [r["step"] for r in recs] == [7, 8, 9]
    assert np.allclose([r["lr"] for r in recs], [1e-3 * 0.25, 1e-3 * 0.5, 1e-3 * 0.75])     # fresh warm-up in the new phase


def test_margin_mse_is_zero_when_the_teacher_is_the_student_and_lr_is_zero(tmp_path):
    m = tiny_model(tmp_path, dropout=0.0)
    b = toy_batches(tmp_path)
    mm = losses.teacher_margins(copy.deepcopy(m), b, len(b))
    np.save(tmp_path / "tm.npy", mm)
    train(m, cfg(tmp_path, objective="margin_mse", teacher_margins=str(tmp_path / "tm.npy"), end_step=6, lr=0.0, resume_every=1000),
          b, device=torch.device("cpu"), log=lambda *_: None)
    recs = [json.loads(l) for l in (tmp_path / "run" / "log.jsonl").read_text().splitlines() if '"loss"' in l]
    assert max(r["loss"] for r in recs) < 1e-8, recs
