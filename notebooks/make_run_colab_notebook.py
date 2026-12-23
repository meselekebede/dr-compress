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
    ("markdown", """## 4b. Development runs: learning rate (about 35 min each on a T4, estimate)
Fixes the PROVISIONAL learning rate. C1 DistilBERT for 10,000 steps at three learning rates, each in its own folder under `thesis_runs/dev/`, from a copy of the
configuration that differs only in `lr` and `train_steps` (the text is edited, so the PROVISIONAL comments stay). Selection uses the loss and pairwise accuracy on the
held-out validation triples, never dev-small. The table also gives the measured seconds per step, which replaces my 20-step estimate."""),
    ("code", """LRS = ['5e-6', '1e-5', '2e-5', '5e-5']   # 5e-6 added 20 Dec 2026 to bracket the best rate
src = open('configs/experiment.yaml', encoding='utf-8').read()
for lr in LRS:
    txt = src.replace('train_steps: 100000', 'train_steps: 10000').replace('lr: 2.0e-5', f'lr: {lr}')
    assert txt != src and f'lr: {lr}' in txt and 'train_steps: 10000' in txt
    cfgp = f'/content/dev_lr{lr}.yaml'; open(cfgp, 'w', encoding='utf-8').write(txt)
    root = f'{ROOT}/thesis_runs/dev/lr{lr}'
    sh(['python', 'scripts/run_experiment.py', '--config', cfgp, '--data-root', DATA, '--triples-dir', TRIPLES, '--runs-root', root,
        '--seed', '42', '--task', 'C1:distilbert'])
"""),
    ("code", """def last_valid(logp):
    v = None
    for l in open(logp):
        j = json.loads(l)
        if 'valid' in j:
            v = j
    return v
print(f"{'lr':>6} {'valid loss':>11} {'valid acc':>10} {'margin':>8} {'s/step':>8}")
for lr in LRS:
    d = f'{ROOT}/thesis_runs/dev/lr{lr}/seed42/distilbert/C1/phase1'
    if not os.path.exists(f'{d}/train_summary.json'):
        print(lr, 'not finished'); continue
    v = last_valid(f'{d}/log.jsonl')['valid']; s = json.load(open(f'{d}/train_summary.json'))
    print(f"{lr:>6} {v['loss']:>11.4f} {v['acc']:>10.4f} {v['margin']:>8.3f} {s['seconds']/10000:>8.3f}")
"""),
    ("markdown", """## 4c. Learning curve: how many steps (N)?
One long run (C1 DistilBERT, 100,000 steps) with validation every 10,000 steps at the chosen learning rate. Because the schedule is warm-up and then constant, every shorter run is a
prefix of this one, so N can be read from the curve: the point after which the validation loss no longer improves by more than a stated margin. Set `LR` to the winner of 4b.
It is also a candidate for the real C1 baseline, but it is only used as the baseline if its settings are final when the run starts."""),
    ("code", """LR = '1e-5'                # <- the winner of 4b (20 Dec 2026)
src = open('configs/experiment.yaml', encoding='utf-8').read()      # (also defined in 4b; repeated so that 4c runs after a restart)
txt = src.replace('lr: 2.0e-5', f'lr: {LR}').replace('training:\\n', 'training:\\n  valid_every: 10000\\n', 1)
assert 'valid_every: 10000' in txt
cfgp = '/content/dev_curve.yaml'; open(cfgp, 'w', encoding='utf-8').write(txt)
root = f'{ROOT}/thesis_runs/dev/curve'
sh(['python', 'scripts/run_experiment.py', '--config', cfgp, '--data-root', DATA, '--triples-dir', TRIPLES, '--runs-root', root,
    '--seed', '42', '--task', 'C1:distilbert'])
"""),
    ("code", """logp = f'{ROOT}/thesis_runs/dev/curve/seed42/distilbert/C1/phase1/log.jsonl'
pts = [json.loads(l) for l in open(logp) if '"valid"' in l]
for j in pts:
    print(f"step {j['step']:>7,}  valid loss {j['valid']['loss']:.4f}  acc {j['valid']['acc']:.4f}  margin {j['valid']['margin']:.3f}")
"""),
    ("markdown", """## 4d. Learning curve: effectiveness at 50,000 and 100,000 steps (decides N)
The validation loss of 4c is too noisy to decide N (about 512 held-out examples: the loss varies by about 9% between neighbouring points, the rule asked for 1%).
The decision therefore uses MRR@10 on dev-small (6,980 queries, full collection) of the two checkpoints saved by 4c, compared with the paired randomisation test.
Rule, fixed BEFORE any MRR@10 of these checkpoints is computed (`MARGIN` is PROVISIONAL until the advisor confirms it): N = 50,000 if MRR@10(100k) - MRR@10(50k) < MARGIN, otherwise N = 100,000.
Run 4c first until it prints that step 100,000 is reached (it resumes from its last checkpoint after a disconnect). Each evaluation encodes 8.84 M passages and is resumable."""),
    ("code", """CURVE = f'{ROOT}/thesis_runs/dev/curve/seed42/distilbert/C1/phase1'
for ck in ('model_step50000', 'model_step100000'):
    if not os.path.isdir(f'{CURVE}/{ck}'):
        print(ck, 'does not exist yet: finish 4c first'); continue
    if os.path.exists(f'{CURVE}/{ck}/eval/dev-small_metrics.json'):
        print(ck, 'already evaluated'); continue
    print('evaluating', ck)
    rc = sh(['python', 'scripts/evaluate_run.py', '--run', f'{CURVE}/{ck}', '--data-root', DATA, '--sets', 'dev-small'])
    print(ck, 'exit', rc)
"""),
    ("code", """import numpy as np
from dr_compress import stats, evaluate
MARGIN = 0.005        # PROVISIONAL: smallest MRR@10 gain that justifies 100,000 instead of 50,000 steps (advisor to confirm; fixed before the evaluation)
qrels = evaluate.load_qrels(f'{DATA}/qrels.dev.small.tsv')
def run_of(ck):
    z = np.load(f'{CURVE}/{ck}/eval/dev-small_top1000.npz')
    return evaluate.run_from_arrays(z['qids'], z['scores'], z['pids'])
a = stats.per_query_scores(run_of('model_step100000'), qrels, 'MRR@10')
b = stats.per_query_scores(run_of('model_step50000'), qrels, 'MRR@10')
r = stats.compare(a, b)
print(f"MRR@10  100k: {r['mean_a']:.4f}   50k: {r['mean_b']:.4f}   difference (100k - 50k): {r['diff']:+.4f}   95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]   p = {r['p_randomization']:.4f}   n = {r['n_queries']}")
print('rule:', 'N = 100,000 (gain >= MARGIN)' if r['diff'] >= MARGIN else 'N = 50,000 (gain < MARGIN)', f'| MARGIN = {MARGIN}')
json.dump(r, open(f'{CURVE}/n_decision.json', 'w'), indent=1, default=float)
"""),
    ("markdown", "## 5. Evaluation on the full collection (8.84 M passages)\nOne model takes from about 0.4 h (2-layer MiniLM) to about 5 h (BERT-base): estimates from the measured speed, see the readiness notes. Finished sets are skipped; an interrupted retrieval resumes. The collection is encoded once for all sets listed."),
    ("code", """import glob
SETS = ['dev-small', 'trec-dl-2019', 'trec-dl-2020']   # TREC DL files are on Drive (checked 19 Dec 2026)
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
