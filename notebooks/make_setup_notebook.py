"""Generates setup_and_cost_colab.ipynb (Drive layout, MS MARCO export + MANIFEST, GPU cost measurement).
Library code is embedded from ../pilot so it is the code that was unit-tested. Run: python make_setup_notebook.py"""
import nbformat as nbf
from pathlib import Path

pilot = Path(__file__).resolve().parents[1] / "pilot"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Setup and cost measurement (Colab, GPU)

**Runtime > Change runtime type > GPU.** Run top to bottom. Each part can be re-run; finished files are skipped.

Does three things: (0) mounts Drive and creates the folder layout, (1) exports MS MARCO passage ranking to Drive with a MANIFEST (SHA-256 per file) and checks the counts,
(2) measures GPU training-step time and encoding throughput for the four candidate models, so the number of runs, levels and seeds can be fixed (Chapter 3, Run budget).

Drive layout (decision of 11 Nov 2026): `MyDrive/Thesis/thesis_data/msmarco_passage/{raw,processed}` and `MyDrive/Thesis/thesis_runs/<run_id>/`.

**Status:** library code unit-tested on CPU only. NOT yet run on Colab: the Drive mount, the `ir_datasets` export, the GPU/fp16 paths, model downloads. Expect small fixes on the first run; `SMOKE = True` below exists for that.
Training-time figures are **lower bounds** (no evaluation, checkpointing, restarts or data loading). Colab GPUs differ between sessions: the GPU type is recorded."""))

for name in ["env_log.py", "irmetrics.py", "pilot_lib.py"]:
    cells.append(code(f"%%writefile {name}\n" + (pilot / name).read_text()))

cells.append(md("## 0. Drive, folders, environment"))
cells.append(code("""!pip -q install ir_datasets ir_measures
import sys, os, json, time, hashlib, shutil, datetime as dt
sys.path.insert(0, '.')
import torch
import env_log, pilot_lib as pl
from google.colab import drive
drive.mount('/content/drive')
assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > GPU'

ROOT = '/content/drive/MyDrive/Thesis'
DATA = f'{ROOT}/thesis_data/msmarco_passage'
RUNS = f'{ROOT}/thesis_runs'
RUN_ID = 'pilot_cost_' + dt.date.today().strftime('%Y%m%d')
RUN = f'{RUNS}/{RUN_ID}'
for p in (f'{DATA}/raw', f'{DATA}/processed', RUN): os.makedirs(p, exist_ok=True)
env, path = env_log.collect(tag='colab_cost', out_dir=RUN)
print(path); print(env['torch']); print(env['nvidia_smi'])"""))

cells.append(md("""## 1. MS MARCO passage ranking: export to Drive, MANIFEST, count check
Exports through `ir_datasets` (collection, dev-small queries, dev-small qrels). Files are built on Colab's local disk and then copied to Drive. Training triples / hard negatives are **not** exported here: the training-data choice is still open (Chapter 3).
Expected: 8,841,823 passages; dev-small 6,980 queries. The cell asserts the passage count and prints the query count: if either differs from what the thesis states, stop and tell me."""))
cells.append(code("""import ir_datasets
from tqdm.auto import tqdm
LOCAL = '/content/msmarco_raw'; os.makedirs(LOCAL, exist_ok=True)
def clean(s): return s.replace('\\t', ' ').replace('\\r', ' ').replace('\\n', ' ')

full = ir_datasets.load('msmarco-passage')
dev = ir_datasets.load('msmarco-passage/dev/small')
files = {}
if not os.path.exists(f'{DATA}/raw/collection.tsv'):
    n = 0
    with open(f'{LOCAL}/collection.tsv', 'w', encoding='utf-8') as f:
        for d in tqdm(full.docs_iter(), total=full.docs_count()):
            f.write(f'{d.doc_id}\\t{clean(d.text)}\\n'); n += 1
    assert n == 8_841_823, f'passage count {n} differs from 8,841,823'
    files['collection.tsv'] = f'{LOCAL}/collection.tsv'
with open(f'{LOCAL}/queries.dev.small.tsv', 'w', encoding='utf-8') as f:
    nq = 0
    for q in dev.queries_iter(): f.write(f'{q.query_id}\\t{clean(q.text)}\\n'); nq += 1
with open(f'{LOCAL}/qrels.dev.small.tsv', 'w', encoding='utf-8') as f:
    nr = 0
    for r in dev.qrels_iter(): f.write(f'{r.query_id}\\t0\\t{r.doc_id}\\t{r.relevance}\\n'); nr += 1
files['queries.dev.small.tsv'] = f'{LOCAL}/queries.dev.small.tsv'; files['qrels.dev.small.tsv'] = f'{LOCAL}/qrels.dev.small.tsv'
print('dev-small queries:', nq, '| qrels rows:', nr)
for name, src in files.items(): shutil.copy(src, f'{DATA}/raw/{name}')

def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''): h.update(b)
    return h.hexdigest()
manifest = {'created_utc': dt.datetime.utcnow().isoformat() + 'Z', 'ir_datasets': ir_datasets.__version__ if hasattr(ir_datasets, '__version__') else 'unknown',
            'source': 'ir_datasets ids msmarco-passage and msmarco-passage/dev/small', 'n_passages_expected': 8_841_823,
            'n_dev_small_queries': nq, 'n_dev_small_qrels': nr, 'files': {}}
for name in sorted(os.listdir(f'{DATA}/raw')):
    p = f'{DATA}/raw/{name}'; manifest['files'][name] = {'bytes': os.path.getsize(p), 'sha256': sha256(p)}
json.dump(manifest, open(f'{DATA}/MANIFEST.json', 'w'), indent=2)
print(json.dumps(manifest, indent=2))"""))

cells.append(md("""## 2. GPU cost measurement
Training-step time (batch 32, query length 32, passage length 128, fp16, in-batch negatives plus one extra negative, pre-tokenised) and encoding throughput over a real sample of the collection. `N_STEPS` is a **placeholder** for the extrapolation, not a recommendation. Model weights do not matter for timing."""))
cells.append(code("""SMOKE = True            # set False for the real measurement
MODELS = ['bert-base-uncased', 'roberta-base', 'distilbert-base-uncased', 'nreimers/MiniLM-L6-H384-uncased']
N_STEPS = 100_000
STEPS, WARM = (5, 2) if SMOKE else (30, 10)
sample = []
with open(f'{DATA}/raw/collection.tsv', encoding='utf-8') as f:
    for line in f:
        sample.append(line.rstrip('\\n').split('\\t', 1)[1])
        if len(sample) == 5000: break
cost = {}
for m in MODELS:
    try:
        t = pl.bench_train_step(m, batch_size=32, q_len=32, p_len=128, steps=STEPS, warmup=WARM)
        e = pl.bench_encode_throughput(m, sample, max_len=128, batch_size=256, pooling='mean')
        h = pl.extrapolate_hours(t['sec_per_step_median'], N_STEPS, e['passages_per_sec'])
        cost[m] = {'train': t, 'encode': e, 'extrapolation': h}
        print(f"{m:36s} {t['params_m']:6.1f}M | {t['sec_per_step_median']:.3f} s/step | peak {t['peak_gpu_gb']:.1f} GB | {e['passages_per_sec']:.0f} passages/s | {h}")
    except Exception as ex:
        print(f'[FAILED] {m}: {type(ex).__name__}: {ex}')
pl.save_json({'smoke': SMOKE, 'gpu': env.get('nvidia_smi'), 'n_steps_placeholder': N_STEPS, 'cost': cost}, f'{RUN}/cost_results.json')
print('saved to', RUN)"""))

cells.append(md("## 3. Check\nList what is now on Drive and send me the numbers printed above (and whether `SMOKE` was True)."))
cells.append(code("""for root in (DATA, RUN):
    for dp, _, fn in os.walk(root):
        for x in fn: print(os.path.join(dp, x), os.path.getsize(os.path.join(dp, x)))"""))

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nbf.write(nb, Path(__file__).with_name("setup_and_cost_colab.ipynb"))
print("written")
