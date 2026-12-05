"""Writes notebooks/run_experiments_colab.ipynb: the notebook for the real runs (training and evaluation).

    python notebooks/make_run_colab_notebook.py [--repo-url https://github.com/<user>/<repo>.git]

The notebook only calls the scripts of the repository (scripts/run_experiment.py, scripts/evaluate_run.py); nothing is implemented in
the notebook itself, so a run is reproducible from the command line. Run notebooks/full_test_colab.ipynb first (it verifies the setup).
"""
import argparse
import json
from pathlib import Path

import colab_common as cc

CELLS = [
    ("markdown", """# Main experiment on Colab (GPU): train and evaluate the models

**Runtime > Change runtime type > T4 GPU.** Run top to bottom. Every task is idempotent: finished models are skipped, an interrupted
phase resumes from its last checkpoint (written every 1,000 steps), so after a disconnect simply run the cells again.

Sections: 0 setup, 1 environment, 2 test report (from `full_test_colab.ipynb`), 3 plan, 4 training, 5 evaluation, 6 what is on Drive.

`FINAL = True` makes the runner refuse to start while PROVISIONAL values remain in the configuration: nothing here is a final result
until that list is empty. Use `CONFIG` and `RUNS_ROOT` to run a development configuration (learning-rate runs, learning-curve test) in a separate folder.
"""),
    ("markdown", cc.INTRO_SETUP),
    ("code", cc.SETUP),
    ("markdown", "## 1. Environment"),
    ("code", cc.INSTALL),
    ("markdown", "## 2. Has this commit passed the full test?\nPrints the report written by `full_test_colab.ipynb`. Run that notebook again after any code change."),
    ("code", """rep = f'{ROOT}/thesis_runs/test_report.json'
if os.path.exists(rep):
    t = json.load(open(rep))
    print('test report:', t['when'], 'commit', t['commit'][:8], 'ALL PASSED' if t['all_passed'] else 'FAILED')
    if t['commit'] != COMMIT:
        print('WARNING: the report belongs to another commit than the one checked out now; run full_test_colab.ipynb again')
    for r in t['results']:
        if not r['ok']:
            print('  FAILED:', r['name'], r['detail'])
else:
    print('no test report found: run full_test_colab.ipynb first')
"""),
    ("markdown", "## 3. Plan\nLists the tasks of the design (28 models for the default configuration) and the number of steps."),
    ("code", """CONFIG = 'configs/experiment.yaml'        # or a development configuration, e.g. configs/dev.yaml
RUNS_ROOT = RUNS                          # e.g. f'{ROOT}/thesis_runs/dev' for development runs
SEED = 42
BASE = ['python', 'scripts/run_experiment.py', '--config', CONFIG, '--data-root', DATA, '--triples-dir', TRIPLES, '--runs-root', RUNS_ROOT]
sh(BASE + ['--plan'])
"""),
    ("markdown", "## 4. Training\nPut the tasks you want in `TASKS` (they run in order; dependencies are trained first). Start with the baselines C0 and C1."),
    ("code", """FINAL = False
TASKS = ['C0:bert', 'C0:roberta', 'C1:distilbert', 'C1:minilm']
args = BASE + ['--seed', str(SEED)] + (['--final'] if FINAL else [])
for t in TASKS:
    args += ['--task', t]
rc = sh(args); print('exit', rc)
"""),
    ("markdown", "## 5. Evaluation on the full collection (8.84 M passages)\nOne model takes from about 0.4 h (2-layer MiniLM) to about 5 h (BERT-base): estimates from the measured speed, see the readiness notes. Finished sets are skipped; an interrupted retrieval resumes. The collection is encoded once for all sets listed."),
    ("code", """import glob
SETS = ['dev-small']            # add 'trec-dl-2019', 'trec-dl-2020' when queries.<set>.tsv and qrels.<set>.tsv are on Drive
for d in sorted(glob.glob(f'{RUNS_ROOT}/seed{SEED}/*/C*')):
    if not os.path.exists(f'{d}/run_summary.json'):
        continue
    if all(os.path.exists(f'{d}/eval/{s}_metrics.json') for s in SETS):
        continue
    print(d)
    sh(['python', 'scripts/evaluate_run.py', '--run', d, '--data-root', DATA, '--sets', *SETS])
"""),
    ("markdown", "## 6. What is on Drive"),
    ("code", """for d in sorted(glob.glob(f'{RUNS_ROOT}/seed{SEED}/*/C*')):
    s = f'{d}/run_summary.json'
    if os.path.exists(s):
        j = json.load(open(s)); m = f'{d}/eval/dev-small_metrics.json'
        mm = json.load(open(m))['metrics']['MRR@10'] if os.path.exists(m) else None
        print(f"{d.replace(RUNS_ROOT, '')}: {j['params_total']:,} params, {j['train_seconds']/3600:.2f} h, peak {j['peak_gpu_gb'] or 0:.1f} GB, MRR@10 {mm}")
"""),
]


def build(cells, repo_url):
    out = []
    for kind, src in cells:
        if kind == "code":
            src = src.replace("__REPO_URL__", repo_url)
        c = dict(cell_type=kind, metadata={}, source=src.splitlines(keepends=True))
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return dict(cells=out, metadata=dict(accelerator="GPU", colab=dict(provenance=[]), kernelspec=dict(display_name="Python 3", name="python3"),
                                         language_info=dict(name="python")), nbformat=4, nbformat_minor=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="https://github.com/meselekebede/dr-compress.git")
    ap.add_argument("--out", default=str(Path(__file__).with_name("run_experiments_colab.ipynb")))
    a = ap.parse_args()
    Path(a.out).write_text(json.dumps(build(CELLS, a.repo_url), indent=1), encoding="utf-8")
    print(a.out, len(CELLS), "cells")


if __name__ == "__main__":
    main()
