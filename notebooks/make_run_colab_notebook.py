"""Writes notebooks/run_experiments_colab.ipynb (the notebook is generated so that its cells stay in step with the scripts).

    python notebooks/make_run_colab_notebook.py [--repo-url https://github.com/<user>/<repo>.git]

The notebook only calls the scripts of the repository (scripts/run_experiment.py, scripts/evaluate_run.py); nothing is implemented in
the notebook itself, so a run is reproducible from the command line.
"""
import argparse
import json
from pathlib import Path

CELLS = [
    ("markdown", """# Main experiment on Colab (GPU): train and evaluate the 28 models

**Runtime > Change runtime type > T4 GPU.** Run top to bottom. Every task is idempotent: finished models are skipped, an interrupted
phase resumes from its last checkpoint (written every 1,000 steps), so after a disconnect simply run the cells again.

Order: 0 setup, 1 environment check, 2 **smoke test** (20 steps, separate folder; run it once per session type), 3 plan,
4 training (one task or a list; `--all` for everything), 5 evaluation on the full collection, 6 what is on Drive.

Nothing here makes a result final: `--final` refuses to run while PROVISIONAL values remain in `configs/experiment.yaml`.
"""),
    ("code", """REPO_URL = "{repo_url}"          # the thesis repository
BRANCH = "main"
import os, sys, subprocess, json, time
from google.colab import drive
drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/Thesis'
DATA = f'{{ROOT}}/thesis_data/msmarco_passage/raw'          # collection.tsv, queries.dev.small.tsv, qrels.dev.small.tsv (+ TREC DL files)
TRIPLES = f'{{ROOT}}/thesis_data/train_triples'              # train_triples_seed42.tsv, valid_triples_seed42.tsv, queries.train.tsv
RUNS = f'{{ROOT}}/thesis_runs/final'
os.makedirs(RUNS, exist_ok=True)
for p in (DATA, TRIPLES, RUNS):
    print(p, os.path.isdir(p))

def sh(args):
    # run a command and show its output live in the cell (plain subprocess.run output does not appear in Colab)
    pr = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in pr.stdout:
        print(line, end='')
    return pr.wait()

try:
    from google.colab import userdata
    tok = userdata.get('GH_TOKEN')                  # only needed while the repository is private (Colab Secrets)
except Exception:
    tok = None
url = REPO_URL.replace('https://', f'https://x-access-token:{{tok}}@') if tok else REPO_URL
if not os.path.isdir('/content/repo'):
    r = subprocess.run(['git', 'clone', '--branch', BRANCH, url, '/content/repo'], capture_output=True, text=True)
    print((r.stderr.replace(tok, '***') if tok else r.stderr)[-400:] or 'cloned')
    r.check_returncode()
else:
    subprocess.run(['git', '-C', '/content/repo', 'pull', '--ff-only'], check=True)
os.chdir('/content/repo')
print(subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout)
"""),
    ("code", """!pip -q install -e . pytrec_eval-terrier safetensors pyyaml psutil
import torch
assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type'
print(torch.__version__, torch.cuda.get_device_name(0))
sh(['python', 'scripts/check_env.py'])
"""),
    ("markdown", "## 2. Smoke test (about 5 minutes)\nTrains a few models for 20 steps on the real checkpoints and the real data, in `_smoke/`. It checks the memory at batch 32, the step time, checkpoint writing to Drive, pruning of the real checkpoints and the whole C0-C5 chain. Results of this step are never used."),
    ("code", """TASKS = ['C0:bert', 'C1:distilbert', 'C2:bert:distilbert', 'C3:distilbert:L1', 'C4:bert:distilbert:L2', 'C5:bert:distilbert:L2',
         'C1:minilm', 'C3:minilm:L2']
args = ['python', 'scripts/run_experiment.py', '--data-root', DATA, '--triples-dir', TRIPLES, '--runs-root', RUNS, '--smoke']
for t in TASKS:
    args += ['--task', t]
t0 = time.time(); rc = sh(args); print('exit', rc, f'{time.time()-t0:.0f} s')
"""),
    ("markdown", "## 3. Plan\n`--plan` lists the 28 tasks and the number of steps. `--final` is added in section 4 only when the configuration has no PROVISIONAL items left."),
    ("code", "!python scripts/run_experiment.py --plan --data-root $DATA --triples-dir $TRIPLES --runs-root $RUNS"),
    ("markdown", "## 4. Training\nPut the tasks you want in `TASKS` (they run in order; dependencies are trained first). `FINAL = True` for the real runs. A 12 h Colab session holds roughly the number of GPU-hours measured in the cost step; start with the baselines C0 and C1."),
    ("code", """FINAL = False
SEED = 42
TASKS = ['C0:bert', 'C0:roberta', 'C1:distilbert', 'C1:minilm']
args = ['python', 'scripts/run_experiment.py', '--data-root', DATA, '--triples-dir', TRIPLES, '--runs-root', RUNS, '--seed', str(SEED)]
args += ['--final'] if FINAL else []
for t in TASKS:
    args += ['--task', t]
rc = sh(args); print('exit', rc)
"""),
    ("markdown", "## 5. Evaluation on the full collection (8.84 M passages)\nOne model takes about as long as one pass of the collection encoding (see the measured encoding throughput). Finished sets are skipped; an interrupted retrieval resumes. Put the run folders to evaluate in `RUN_DIRS`."),
    ("code", """import glob
RUN_DIRS = sorted(glob.glob(f'{RUNS}/seed{SEED}/*/C*'))
SETS = ['dev-small']            # add 'trec-dl-2019', 'trec-dl-2020' when queries.<set>.tsv and qrels.<set>.tsv are on Drive
for d in RUN_DIRS:
    if not os.path.exists(f'{d}/run_summary.json') or os.path.exists(f'{d}/eval/dev-small_metrics.json'):
        continue
    print(d)
    sh(['python', 'scripts/evaluate_run.py', '--run', d, '--data-root', DATA, '--sets', *SETS])
"""),
    ("markdown", "## 6. What is on Drive"),
    ("code", """for d in sorted(glob.glob(f'{RUNS}/seed{SEED}/*/C*')):
    s = f'{d}/run_summary.json'
    if os.path.exists(s):
        j = json.load(open(s)); m = f'{d}/eval/dev-small_metrics.json'
        mm = json.load(open(m))['metrics']['MRR@10'] if os.path.exists(m) else None
        print(f"{d.replace(RUNS, '')}: {{j['params_total']:,}} params, {{j['train_seconds']/3600:.2f}} h, MRR@10 {{mm}}")
"""),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="https://github.com/OWNER/REPO.git")
    ap.add_argument("--out", default=str(Path(__file__).with_name("run_experiments_colab.ipynb")))
    a = ap.parse_args()
    cells = []
    for kind, src in CELLS:
        src = src.replace("{repo_url}", a.repo_url) if kind == "code" else src
        if kind == "code":
            src = src.replace("{{", "{").replace("}}", "}")
        lines = src.splitlines(keepends=True)
        c = dict(cell_type=kind, metadata={}, source=lines)
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    nb = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(provenance=[]), kernelspec=dict(display_name="Python 3", name="python3"),
                                         language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
    Path(a.out).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(a.out, len(cells), "cells")


if __name__ == "__main__":
    main()
