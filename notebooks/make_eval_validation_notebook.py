"""Generates eval_validation_colab.ipynb: validates the full-collection streaming evaluation by reproducing a published number.
The library code is embedded from ../src and ../pilot so the notebook runs the tested code. Run: python make_eval_validation_notebook.py"""
import nbformat as nbf
from pathlib import Path

root = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md("""# Validate the full-collection evaluation (Colab, GPU runtime)

**Purpose.** Before any of our own models is trained, check that our evaluation pipeline (encode all 8,841,823 passages, exact search, MRR@10 / nDCG@10 / Recall@k) reproduces a number published by someone else.

**Reference (written down before the run).** Model `sebastian-hofstaetter/distilbert-dot-margin_mse-T2-msmarco` (DistilBERT, CLS pooling, dot product). Its Hugging Face model card gives, for retrieval on MS MARCO dev, **MRR@10 = 0.323 and Recall@1000 = 0.957**
(row "Margin-MSE BERT_Dot"; the card does not state the number of dev queries or the maximum lengths used).
**Acceptance rule, fixed now:** |our MRR@10 - 0.323| <= 0.010 and |our Recall@1000 - 0.957| <= 0.010. If the result is outside, the pipeline is not used until the difference is explained
(first suspects: maximum lengths 32/200 chosen here, pooling, scoring, fp16, the dev query set). A pass shows that the pipeline is consistent with a published number for one model; it does not show that it is correct for every model.

**Status:** library unit-tested on CPU with a tiny random model only. NOT yet run on a GPU, on the real collection or with the real model. The run is resumable (state is saved to Drive every 10 chunks); run time is unknown, my guess is a few hours on a T4.
Dev queries are the 6,980 dev-small queries exported on 11 Nov 2026."""),
         code("import os\nos.makedirs('dr_compress', exist_ok=True)")]
for rel, dst in [("src/dr_compress/__init__.py", "dr_compress/__init__.py"), ("src/dr_compress/data.py", "dr_compress/data.py"),
                 ("src/dr_compress/modeling.py", "dr_compress/modeling.py"), ("src/dr_compress/losses.py", "dr_compress/losses.py"),
                 ("src/dr_compress/retrieval.py", "dr_compress/retrieval.py"), ("pilot/irmetrics.py", "irmetrics.py"),
                 ("pilot/env_log.py", "env_log.py")]:
    txt = (root / rel).read_text()
    cells.append(code(f"%%writefile {dst}\n" + (txt if txt.strip() else "# package marker\n")))
cells += [
    md("## 0. Setup: Drive, collection copy, environment record"),
    code("""!pip -q install ir_measures pytrec_eval-terrier
import sys, os, json, time, shutil, datetime as dt
sys.path.insert(0, '.')
import numpy as np, torch
assert torch.cuda.is_available(), 'Runtime > Change runtime type > GPU'
from google.colab import drive
drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/Thesis'
RAW = f'{ROOT}/thesis_data/msmarco_passage/raw'
RUN = f'{ROOT}/thesis_runs/eval_validation_{dt.date.today():%Y%m%d}'
os.makedirs(RUN, exist_ok=True)
t = time.time()
if not os.path.exists('/content/collection.tsv'):
    shutil.copy(f'{RAW}/collection.tsv', '/content/collection.tsv')
print('collection copied in', round(time.time() - t), 's; bytes', os.path.getsize('/content/collection.tsv'), '(expected 3047540622)')
assert os.path.getsize('/content/collection.tsv') == 3047540622
import env_log
env, path = env_log.collect(tag='colab_eval_validation', out_dir=RUN)
print(path); print(env['torch']); print(env['nvidia_smi'])"""),
    md("## 1. Load collection (byte offsets), queries, qrels, and the reference model"),
    code("""from dr_compress import data, retrieval
from dr_compress.modeling import DualEncoder
import irmetrics
col = data.Collection('/content/collection.tsv', '/content/offsets.npy')
assert len(col) == 8_841_823, len(col)
print(col.get(0)[:100]); print(col.get(8_841_822)[:100])
queries = data.read_queries(f'{RAW}/queries.dev.small.tsv')
qids = list(queries)
qrels = {}
for line in open(f'{RAW}/qrels.dev.small.tsv'):
    q, _, p, r = line.split()
    if int(r) > 0: qrels.setdefault(q, {})[p] = int(r)
assert len(queries) == 6980 and sum(len(v) for v in qrels.values()) == 7437
MODEL = 'sebastian-hofstaetter/distilbert-dot-margin_mse-T2-msmarco'
model = DualEncoder.from_pretrained(MODEL, pooling='cls', normalize=False, max_q_len=32, max_p_len=200).cuda().eval()
print('params (total, embedding, non-embedding):', model.n_params())"""),
    md("## 2. Small consistency check (100,000 passages): streamed search vs brute force, fp32 and fp16"),
    code("""sub_q = [queries[q] for q in qids[:20]]
chunks = list(col.iter_chunks(100_000, 0, 100_000))
texts = chunks[0][1]
for fp16 in (False, True):
    qe = retrieval.encode_texts(model, sub_q, 'q', 64)
    full = retrieval.encode_texts(model, texts, 'p', 256, fp16)
    ref_s, ref_i = torch.topk(qe @ full.T, 100, dim=1)
    s, i = retrieval.streaming_topk(model, qe, col.iter_chunks(20_000, 0, 100_000), k=100, batch_size=256, fp16=fp16)
    overlap = np.mean([len(set(i[r]) & set(ref_i[r].cpu().numpy())) / 100 for r in range(20)])
    print('fp16' if fp16 else 'fp32', 'top-100 overlap streamed vs brute force:', round(float(overlap), 4), '(expect about 1.0; boundary ties can differ)')"""),
    md("## 3. Full run over all 8,841,823 passages (resumable; progress printed)"),
    code("""STATE = f'{RUN}/state.npz'
t0 = time.time()
def progress(n, sec):
    if (n // 50_000) % 10 == 0:
        print(f'{n/1e6:6.2f} M passages | {sec/60:6.1f} min this session | {n/sec:7.0f} passages/s', flush=True)
scores, pids = retrieval.streaming_eval(model, [queries[q] for q in qids], col, k=1000, chunk_size=50_000, batch_size=256,
                                        fp16=True, state_path=STATE, save_every=10, progress=progress)
np.savez_compressed(f'{RUN}/top1000_dev_small.npz', qids=np.array(qids), scores=scores, pids=pids)
print('done in', round((time.time() - t0) / 60, 1), 'min (this session)')"""),
    md("## 4. Metrics, cross-check with ir_measures / pytrec_eval, comparison with the published numbers"),
    code("""run = retrieval.to_run([str(q) for q in qids], scores, pids)
ours = irmetrics.evaluate(run, qrels, mrr_k=10, recall_ks=(100, 1000), ndcg_k=10)
cc = irmetrics.cross_check_pytrec(run, qrels)   # authoritative: pytrec_eval, trec_eval tie-break
cc_irm = irmetrics.cross_check(run, qrels)        # informational only (its RR uses another tie rule)
print(json.dumps(ours, indent=2)); print(json.dumps(cc, indent=2)); print({k: v['abs_diff'] for k, v in (cc_irm or {}).items()})
REF = {'MRR@10': 0.323, 'Recall@1000': 0.957}
checks = {m: dict(ours=ours[m], published=REF[m], abs_diff=abs(ours[m] - REF[m]), ok=abs(ours[m] - REF[m]) <= 0.010) for m in REF}
mismatch = [k for k, v in (cc or {}).items() if v['abs_diff'] > 1e-6] if cc else ['pytrec_eval missing']
print(json.dumps(checks, indent=2)); print('cross-check mismatches (>1e-6):', mismatch)
json.dump(dict(model=MODEL, metrics=ours, cross_check=cc, vs_published=checks, max_q_len=32, max_p_len=200, fp16=True,
               n_queries=len(qids), note='pre-registered tolerance 0.010; reference = model card, number of dev queries not stated there'),
          open(f'{RUN}/eval_validation_results.json', 'w'), indent=2)
print('PASS' if all(v['ok'] for v in checks.values()) and not mismatch else 'NOT ACCEPTED: explain the difference before using this pipeline')"""),
]
nb = nbf.v4.new_notebook(cells=cells); nb.metadata["accelerator"] = "GPU"
nbf.write(nb, Path(__file__).with_name("eval_validation_colab.ipynb")); print("written", len(cells), "cells")
