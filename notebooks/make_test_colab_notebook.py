"""Writes notebooks/full_test_colab.ipynb: the complete verification of the setup on Colab, with automatic PASS/FAIL checks.

    python notebooks/make_test_colab_notebook.py [--repo-url ...]

What it checks (about 20-30 minutes on a T4; results go to Drive/thesis_runs/test_report.json, and the test folder is removed at the end):
  1 the unit tests of the repository (CPU)            2 the data on Drive (collection size, dev queries, triples)
  3 a 20-step smoke chain on REAL checkpoints: BERT and RoBERTa teachers, DistilBERT and MiniLM students, C0-C5, both pruning levels,
    stored teacher margins, parameter counts, peak GPU memory
  4 resume: a finished task is rebuilt from its last checkpoint and gives identical weights
  5 evaluation of two query sets in ONE pass over a 100,000-passage slice, with the pytrec_eval cross-check
  6 the CPU measurement script on real queries and passages        7 the demo search on a trained smoke model
Nothing here produces a result: the models have 20 training steps and the evaluation uses a slice of the collection.
"""
import argparse
import json
from pathlib import Path

import colab_common as cc
from make_run_colab_notebook import build

CELLS = [
    ("markdown", """# Full test of the experiment setup (Colab, GPU)

**Runtime > Change runtime type > T4 GPU.** Run top to bottom; each check prints PASS or FAIL and the last cell writes a report that
`run_experiments_colab.ipynb` reads. Run it again after every code change (`git pull` is part of the setup cell).

Nothing here is a result: the models are trained for 20 steps, and the evaluation uses a slice of the collection.
"""),
    ("markdown", cc.INTRO_SETUP),
    ("code", cc.SETUP + '''
RESULTS = []
def check(name, ok, detail=''):
    RESULTS.append(dict(name=name, ok=bool(ok), detail=str(detail)))
    print(('PASS  ' if ok else 'FAIL  ') + name + (f'  [{detail}]' if detail != '' else ''))

def note(text):
    print('NOTE  ' + text)

TEST_RUNS = f'{ROOT}/thesis_runs/_test'
if os.path.isdir(TEST_RUNS):
    shutil.rmtree(TEST_RUNS)           # always start from nothing
os.makedirs(TEST_RUNS)
'''),
    ("markdown", "## 1. Environment and GPU"),
    ("code", cc.INSTALL + '''
check('GPU is a T4 or better', torch.cuda.get_device_properties(0).total_memory > 14e9, torch.cuda.get_device_name(0))
import transformers
check('transformers imports', True, transformers.__version__)
'''),
    ("markdown", "## 2. Unit tests of the repository (CPU, about 3 minutes)"),
    ("code", '''env = dict(os.environ, PYTHONPATH='src:pilot:tests')
pr = subprocess.run([sys.executable, '-m', 'pytest', 'tests', '-q', '-x', '-p', 'no:cacheprovider'], env=env, capture_output=True, text=True)
print(pr.stdout[-2500:] + pr.stderr[-800:])
check('unit tests', pr.returncode == 0, (pr.stdout.strip().splitlines() or ['no output'])[-1])
'''),
    ("markdown", "## 3. Data on Drive"),
    ("code", '''from dr_compress import data
col = data.Collection(f'{DATA}/collection.tsv', offsets_cache=f'{DATA}/collection.offsets.npy')   # first run builds and caches the offsets
check('collection has 8,841,823 passages', len(col) == 8_841_823, f'{len(col):,}')
q = data.read_queries(f'{DATA}/queries.dev.small.tsv')
check('dev-small has 6,980 queries', len(q) == 6980, len(q))
qr = [l for l in open(f'{DATA}/qrels.dev.small.tsv', encoding='utf-8') if l.strip()]
check('dev-small qrels file is not empty', len(qr) > 7000, f'{len(qr):,} lines')
tr = data.read_triples(f'{TRIPLES}/train_triples_seed42.tsv')
from dr_compress import config as cfgmod
N = cfgmod.load('configs/experiment.yaml')['design']['train_steps']
avail = len(tr) // 32
check('training triples exist for at least 99 % of N steps at batch 32', avail >= 0.99 * N, f'{avail:,} batches, N = {N:,}')
note(f'N up to {avail:,} steps reads every triple once; larger N repeats the first batches (identically for all configurations)')
check('validation triples exist', os.path.exists(f'{TRIPLES}/valid_triples_seed42.tsv'))
check('training queries file exists', os.path.exists(f'{TRIPLES}/queries.train.tsv'))
del tr
'''),
    ("markdown", "## 4. Smoke chain on real checkpoints (about 10 minutes)\n20 steps per phase, written to `thesis_runs/_test/_smoke/`. Includes RoBERTa (different tokenizer and position handling) and every configuration C0-C5."),
    ("code", '''TASKS = ['C0:bert', 'C0:roberta', 'C1:distilbert', 'C1:minilm', 'C2:bert:distilbert', 'C2:roberta:minilm',
         'C3:distilbert:L1', 'C3:minilm:L2', 'C4:bert:distilbert:L2', 'C4:roberta:minilm:L1', 'C5:bert:distilbert:L2', 'C5:roberta:minilm:L1']
args = ['python', 'scripts/run_experiment.py', '--smoke', '--data-root', DATA, '--triples-dir', TRIPLES, '--runs-root', TEST_RUNS]
for t in TASKS:
    args += ['--task', t]
t0 = time.time(); rc = sh(args)
check('smoke chain exits with 0', rc == 0, f'{time.time() - t0:.0f} s')
'''),
    ("code", '''S = f'{TEST_RUNS}/_smoke/seed42'
def summ(rel):
    return json.load(open(f'{S}/{rel}/run_summary.json'))
expected = {'distilbert/C1': 66_362_880, 'distilbert/C3_L1': 52_187_136, 'bert-distilbert/C4_L2': 38_011_392,
            'bert-distilbert/C5_L2': 38_011_392, 'minilm/C1': 22_565_376, 'minilm/C3_L2': 15_467_520}
for rel, n in expected.items():
    try:
        got = summ(rel)['params_total']
        check(f'parameters {rel}', got == n, f'{got:,}')
    except Exception as e:
        check(f'parameters {rel}', False, repr(e))
layers = {'roberta-minilm/C4_L1': 4, 'roberta-minilm/C5_L1': 4, 'minilm/C3_L2': 2, 'roberta/C0': 12, 'bert/C0': 12}
for rel, n in layers.items():
    try:
        got = summ(rel)['structure']['n_layers']
        check(f'layers {rel}', got == n, got)
    except Exception as e:
        check(f'layers {rel}', False, repr(e))
import glob, numpy as np
sums = [json.load(open(p)) for p in glob.glob(f'{S}/*/*/run_summary.json')]
check('all 12 smoke tasks wrote a summary', len(sums) == 12, len(sums))
peak = max((s['peak_gpu_gb'] or 0) for s in sums)
check('peak GPU memory below 12 GB at batch 32', peak < 12, f'{peak:.1f} GB')
m = np.load(f'{S}/bert/margins_20.npy')
check('teacher margins: one value per training triple', m.shape == (20 * 32,) and np.isfinite(m).all(), m.shape)
check('pruned_init saved for pruned runs', os.path.exists(f'{S}/bert-distilbert/C4_L2/pruned_init/prune_spec.json'))
'''),
    ("markdown", "## 5. Resume\nDeletes the finished model of one task (keeping its training checkpoint) and runs the task again: the weights must come back identical."),
    ("code", '''d = f'{S}/distilbert/C1'
before = json.load(open(f'{d}/run_summary.json'))['sha256_model']
shutil.rmtree(f'{d}/final'); os.remove(f'{d}/run_summary.json')
rc = sh(['python', 'scripts/run_experiment.py', '--smoke', '--data-root', DATA, '--triples-dir', TRIPLES, '--runs-root', TEST_RUNS, '--task', 'C1:distilbert'])
after = json.load(open(f'{d}/run_summary.json'))['sha256_model'] if os.path.exists(f'{d}/run_summary.json') else None
check('resume rebuilds identical weights from the last checkpoint', rc == 0 and before == after, f'{(before or "")[:10]} / {(after or "")[:10]}')
'''),
    ("markdown", "## 6. Evaluation: two query sets in one pass, 100,000-passage slice\nThe second set is made from the first 300 dev-small queries, only to have two sets. The collection must be encoded once (progress reaches 100,000 passages once)."),
    ("code", '''os.makedirs('/content/extra', exist_ok=True)
ql = open(f'{DATA}/queries.dev.small.tsv', encoding='utf-8').read().splitlines()[:300]
ids = {l.split('\\t')[0] for l in ql}
open('/content/extra/queries.devB.tsv', 'w', encoding='utf-8').write('\\n'.join(ql) + '\\n')
open('/content/extra/qrels.devB.tsv', 'w', encoding='utf-8').write(''.join(l for l in open(f'{DATA}/qrels.dev.small.tsv', encoding='utf-8') if l.split()[0] in ids))
pr = subprocess.run(['python', 'scripts/evaluate_run.py', '--run', f'{S}/minilm/C3_L2', '--data-root', DATA, '--sets', 'dev-small', 'devB',
                     '--set-files', 'devB=/content/extra/queries.devB.tsv,/content/extra/qrels.devB.tsv', '--limit-passages', '100000'],
                    capture_output=True, text=True)
print(pr.stdout[-1200:] + pr.stderr[-600:])
e = f'{S}/minilm/C3_L2/eval_partial_100000'
check('evaluation exits with 0', pr.returncode == 0)
check('both sets scored', all(os.path.exists(f'{e}/{n}_metrics.json') for n in ('dev-small', 'devB')))
check('collection encoded once for both sets', pr.stdout.count('100,000 passages,') == 1, pr.stdout.count('100,000 passages,'))
check('pytrec_eval cross-check agrees (both sets)', pr.stdout.count('cross-check ok: True') == 2, pr.stdout.count('cross-check ok: True'))
check('partial results are kept apart from real ones', not os.path.exists(f'{S}/minilm/C3_L2/eval'))
'''),
    ("markdown", "## 7. CPU measurement script (timings on Colab's CPU are not results)"),
    ("code", '''pr = subprocess.run(['python', 'scripts/final_cpu_measure.py', '--run', f'{S}/minilm/C3_L2', '--run', f'{S}/distilbert/C1', '--data-root', DATA,
                     '--out', '/content/cpu_test.jsonl', '--rounds', '2', '--repeats', '30', '--warmup', '3', '--passage-batch', '8',
                     '--passage-repeats', '2', '--search-sizes', '10000'], capture_output=True, text=True)
print(pr.stdout[-800:] + pr.stderr[-600:])
recs = [json.loads(l) for l in open('/content/cpu_test.jsonl')] if os.path.exists('/content/cpu_test.jsonl') else []
check('CPU measurement ran on real queries and passages', pr.returncode == 0 and len(recs) == 4 and recs[0]['real_queries'] and recs[0]['real_passages'], len(recs))
check('a 2-layer model is smaller on disk than a 6-layer one', len({r['size_bytes'] for r in recs}) == 2 and min(r['size_bytes'] for r in recs if r['structure']['n_layers'] == 2) < min(r['size_bytes'] for r in recs if r['structure']['n_layers'] == 6))
'''),
    ("markdown", "## 8. Demo search on a trained smoke model"),
    ("code", '''from dr_compress.search_index import read_documents, load_search_model
docs = read_documents('demo/sample_docs.jsonl')
sm = load_search_model('test', f'{S}/minilm/C3_L2', docs, cache_dir='/content/demo_cache')
res = sm.search('how do vaccines work', 3)
check('demo search returns 3 results with timings', len(res['hits']) == 3 and res['encode_ms'] > 0, f"{res['encode_ms']:.1f} ms")
check('demo reports a 2-layer model', sm.info['n_layers'] == 2, sm.info['n_layers'])
'''),
    ("markdown", "## 9. Report and clean-up"),
    ("code", '''ok = all(r['ok'] for r in RESULTS)
rep = dict(when=dt.datetime.now().isoformat(timespec='seconds'), commit=COMMIT, all_passed=ok, results=RESULTS,
           torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0))
json.dump(rep, open(f'{ROOT}/thesis_runs/test_report.json', 'w'), indent=2)
CLEAN = True
if CLEAN:
    shutil.rmtree(TEST_RUNS, ignore_errors=True)
for r in RESULTS:
    if not r['ok']:
        print('FAIL', r['name'], r['detail'])
print(f"{sum(r['ok'] for r in RESULTS)} of {len(RESULTS)} checks passed:", 'ALL PASSED' if ok else 'NOT READY, send me the FAIL lines')
'''),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="https://github.com/meselekebede/dr-compress.git")
    ap.add_argument("--out", default=str(Path(__file__).with_name("full_test_colab.ipynb")))
    a = ap.parse_args()
    Path(a.out).write_text(json.dumps(build(CELLS, a.repo_url), indent=1), encoding="utf-8")
    print(a.out, len(CELLS), "cells")


if __name__ == "__main__":
    main()
