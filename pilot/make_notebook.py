"""Regenerates pilot_colab.ipynb from env_log.py, irmetrics.py and pilot_lib.py, so the code in the notebook
is byte-for-byte the code that was unit-tested. Run: python make_notebook.py"""
import nbformat as nbf
from pathlib import Path

here = Path(__file__).parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Pilot (14-16 Oct 2026): pipeline check and cost measurement

**Runtime > Change runtime type > GPU** before running. Run cells top to bottom.

**This is a pilot, not an experiment.** It does four things: (1) logs the environment, (2) checks our metric code against `ir_measures`,
(3) runs pretrained retrievers on a small MS MARCO *pool* to confirm the pipeline works and to test the pooling/instruction hypothesis about Report 2's BGE result,
(4) times one training step and corpus encoding per candidate model so the real experiments can be costed.

Pool-based scores are **not comparable** with published MS MARCO numbers. Set `SMOKE = True` for a fast first run to catch errors.

**Status:** the library code was unit-tested on CPU with a tiny local model. NOT tested here: GPU/fp16 paths, `ir_datasets` download, Hugging Face model downloads, SentenceTransformers cells."""))

for name in ["env_log.py", "irmetrics.py", "pilot_lib.py"]:
    cells.append(code(f"%%writefile {name}\n" + (here / name).read_text()))

cells.append(code("""!pip -q install ir_datasets ir_measures sentence-transformers
import sys, json, time; sys.path.insert(0, '.')
import torch, numpy as np
import env_log, irmetrics as im, pilot_lib as pl
assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > GPU'
env, path = env_log.collect(tag='colab_pilot', out_dir='logs')
print(path); print(env['torch']); print(env['nvidia_smi'])"""))

cells.append(md("## 1. Metric check (our implementation vs ir_measures)"))
cells.append(code("im._selftest()"))

cells.append(md("## 2. Build the pilot pool\nQueries + all their relevant passages + random distractors. First run downloads the MS MARCO passage collection (about 1 GB)."))
cells.append(code("""SMOKE = True           # set False for the real pilot run
N_QUERIES, N_DISTRACTORS = (50, 2_000) if SMOKE else (500, 50_000)
pool = pl.build_pool(N_QUERIES, N_DISTRACTORS)
qids, dids = list(pool['queries']), list(pool['passages'])
qtext = [pool['queries'][q] for q in qids]; ptext = [pool['passages'][d] for d in dids]
print(len(qids), 'queries |', len(dids), 'passages |', sum(len(v) for v in pool['qrels'].values()), 'judgements')
open('pilot_queries.txt', 'w', encoding='utf-8').write('\\n'.join(qtext))   # used later for laptop latency runs
import random as _r
open('pilot_passages.txt', 'w', encoding='utf-8').write('\\n'.join(t.replace('\\n', ' ') for t in _r.Random(0).sample(ptext, min(500, len(ptext)))))   # CPU document-encoding test
floor = im.evaluate(pl.random_baseline(pool['qrels'], dids), pool['qrels'], 10, (100,))
print('random floor:', {k: round(v, 4) for k, v in floor.items()})"""))

cells.append(md("""## 3. Pretrained retrievers on the pool + BGE pooling test
Hypothesis to test (from my review of Report 2): BGE scored ~0 zero-shot because the pipeline used **mean pooling and no query instruction**, while BGE expects **CLS pooling** (and an instruction on queries).
I recalled these settings from memory: confirm them against the BAAI/bge-base-en-v1.5 model card. If native settings score far higher than the mean-pooling variant, that supports the hypothesis (it does not prove Report 2's cause)."""))
cells.append(code("""from transformers import AutoModel, AutoTokenizer
from sentence_transformers import SentenceTransformer
Q_LEN, P_LEN = 32, 256
INSTR = 'Represent this sentence for searching relevant passages: '   # recalled; verify on the model card
results = {}
def score(name, Q, D):
    run = pl.retrieve(Q, D, qids, dids, k=100)
    m = im.evaluate(run, pool['qrels'], 10, (100,)); results[name] = m
    print(f"{name:55s}", {k: round(v, 4) for k, v in m.items()})
    return run

def raw(name_hf, pooling, normalize, q_prefix=''):
    tok = AutoTokenizer.from_pretrained(name_hf); mod = AutoModel.from_pretrained(name_hf).cuda()
    Q = pl.encode(mod, tok, qtext, Q_LEN, 128, pooling, normalize, q_prefix)
    D = pl.encode(mod, tok, ptext, P_LEN, 128, pooling, normalize)
    del mod; torch.cuda.empty_cache(); return Q, D

def attempt(label, fn):
    try: fn()
    except Exception as e: print(f'[FAILED] {label}: {type(e).__name__}: {e}')

# TAS-B: CLS pooling + dot product (model card verified earlier in this project)
attempt('tas-b', lambda: score('TAS-B (cls, dot)', *raw('sebastian-hofstaetter/distilbert-dot-tas_b-b256-msmarco', 'cls', False)))

# msmarco-bert-base-dot-v5 via SentenceTransformers (uses the model's own pooling config)
def dot_v5():
    st = SentenceTransformer('sentence-transformers/msmarco-bert-base-dot-v5', device='cuda')
    score('msmarco-bert-base-dot-v5 (ST native, dot)', st.encode(qtext, batch_size=128), st.encode(ptext, batch_size=128))
attempt('dot-v5', dot_v5)

# BGE: native config vs deliberately 'wrong' variants
def bge():
    st = SentenceTransformer('BAAI/bge-base-en-v1.5', device='cuda')
    D = st.encode(ptext, batch_size=128, normalize_embeddings=True)
    score('BGE ST native, query WITH instruction', st.encode([INSTR + q for q in qtext], batch_size=128, normalize_embeddings=True), D)
    score('BGE ST native, query NO instruction', st.encode(qtext, batch_size=128, normalize_embeddings=True), D)
    del st; torch.cuda.empty_cache()
    score('BGE raw: MEAN pooling, no instruction (Report-2-like)', *raw('BAAI/bge-base-en-v1.5', 'mean', True))
    score('BGE raw: CLS pooling, no instruction', *raw('BAAI/bge-base-en-v1.5', 'cls', True))
    score('BGE raw: CLS pooling, WITH instruction', *raw('BAAI/bge-base-en-v1.5', 'cls', True, INSTR))
attempt('bge', bge)
print('\\nrandom floor:', {k: round(v, 4) for k, v in floor.items()})"""))

cells.append(md("""## 4. Cost measurement on this GPU
Training-step time (batch 32, query length 32, passage length 128, fp16, in-batch negatives + one extra negative, pre-tokenised, so data-loading time is excluded) and corpus-encoding throughput. Model weights do not matter for timing. **Estimates are lower bounds** (no evaluation, checkpointing, restarts or data loading). Record the GPU type printed in section 0: Colab GPUs differ between sessions.
Check the MiniLM checkpoint id exists; a failed load is reported and skipped."""))
cells.append(code("""MODELS = ['bert-base-uncased', 'roberta-base', 'distilbert-base-uncased', 'nreimers/MiniLM-L6-H384-uncased']
N_STEPS = 100_000        # placeholder training length for the extrapolation; NOT a recommendation
STEPS, WARM = (5, 2) if SMOKE else (30, 10)
cost = {}
for m in MODELS:
    try:
        t = pl.bench_train_step(m, batch_size=32, q_len=32, p_len=128, steps=STEPS, warmup=WARM)
        e = pl.bench_encode_throughput(m, ptext[:5000], max_len=128, batch_size=256, pooling='mean')
        h = pl.extrapolate_hours(t['sec_per_step_median'], N_STEPS, e['passages_per_sec'])
        cost[m] = {'train': t, 'encode': e, 'extrapolation': h}
        print(f"{m:36s} {t['params_m']:6.1f}M params | {t['sec_per_step_median']:.3f} s/step | peak {t['peak_gpu_gb']:.1f} GB | "
              f"{e['passages_per_sec']:.0f} passages/s | train {h['train_hours']:.1f} h per {N_STEPS:,} steps | corpus encode {h['encode_corpus_hours']:.1f} h")
    except Exception as ex:
        print(f'[FAILED] {m}: {type(ex).__name__}: {ex}')"""))

cells.append(md("## 5. Save and download\nSend me the zip (and note whether `SMOKE` was True)."))
cells.append(code("""import shutil, os
pl.save_json({'smoke': SMOKE, 'pool': {'n_queries': len(qids), 'n_passages': len(dids)}, 'floor': floor,
              'retrieval': results, 'cost': cost}, 'logs/pilot_results.json')
shutil.copy('pilot_queries.txt', 'logs/pilot_queries.txt'); shutil.copy('pilot_passages.txt', 'logs/pilot_passages.txt')
shutil.make_archive('pilot_output', 'zip', 'logs')
try:
    from google.colab import files; files.download('pilot_output.zip')
except Exception as e: print('Download manually from the file browser:', e)"""))

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
nb.metadata["accelerator"] = "GPU"
nbf.validate(nb)
nbf.write(nb, here / "pilot_colab.ipynb")
print("written", here / "pilot_colab.ipynb", "cells:", len(cells))
