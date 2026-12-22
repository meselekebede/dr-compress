"""Writes notebooks/kaggle_run.ipynb: the long training runs on Kaggle's free GPU (background 'Save & Run All', 12 h per run).

    python notebooks/make_kaggle_notebook.py [--repo-url https://github.com/<user>/<repo>.git]

Like the Colab notebooks it only calls the repository scripts. Differences: no Drive (data come from the attached Kaggle dataset, runs are
written to /kaggle/working and kept as the notebook's output), a time budget so that the run stops before Kaggle's 12-hour limit (a run that
exceeds it loses its saved output), and a hand-over of finished and half-finished runs from one session to the next.
NOT yet run on Kaggle: the first run is MODE = 'smoke'.
"""
import argparse
import json
from pathlib import Path

CELLS = [
    ("markdown", """# Long runs on Kaggle (free GPU)

**Before the first run** (notebook settings, right-hand panel): Accelerator = GPU (T4 is the type of our timing data; `T4 x2` also works, only one GPU is used),
Internet = On (needs a phone-verified account), Add data = your private dataset with the `thesis_data` folder, Add-ons > Secrets = `GH_TOKEN`
(only while the repository is private).

`MODE` (first code cell): `smoke` (20-step pipeline test and a speed test of 300 steps, about 15 minutes), `train` (the tasks in `TASKS`, with a time budget),
`eval` (full-collection evaluation of the finished models in `TASKS`). Use **Save Version > Save & Run All** to run in the background: the browser can be closed.

**Hand-over between sessions.** At the end of a session everything in `/kaggle/working/thesis_runs` is saved as the output of the notebook version.
For the next session open the notebook settings, Add data > Notebooks output files > your notebook; the setup cell finds `thesis_runs` there and copies it
back, and every task continues from its last checkpoint (`resume.pt` is written every 1,000 steps). The output limit is 20 GB: the last cell trims finished phases.
"""),
    ("code", """MODE = 'smoke'              # 'smoke' | 'train' | 'eval'
SEED = 42
BUDGET_HOURS = 11.0         # a Kaggle batch run that exceeds 12 h loses its output; training stops cleanly before that
TRANSFORMERS = '5.24.0'     # PROVISIONAL version pin (decision log, 7 Dec 2026); the laptop must load Colab/Kaggle checkpoints identically
TASKS = ['C0:bert']         # tasks in dependency order; see python scripts/run_experiment.py --plan
CONFIG = 'configs/experiment.yaml'
LR_OVERRIDE = None          # e.g. '1e-5' for a development configuration; the final configuration carries the chosen value
"""),
    ("code", """REPO_URL = "__REPO_URL__"
import os, sys, subprocess, json, time, shutil, glob
def sh(args, env=None, budget_s=None):
    pr = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    t0 = time.time()
    import threading
    def watchdog():
        while pr.poll() is None:
            if budget_s and time.time() - t0 > budget_s:
                print(f'*** time budget of {budget_s/3600:.1f} h reached: stopping the run (it resumes from the last checkpoint next session)')
                pr.terminate(); return
            time.sleep(20)
    threading.Thread(target=watchdog, daemon=True).start()
    for line in pr.stdout:
        print(line, end='')
    return pr.wait()

def find_dir(name, depth=4):
    for root, dirs, _ in os.walk('/kaggle/input'):
        if root.count(os.sep) - '/kaggle/input'.count(os.sep) > depth:
            dirs[:] = []; continue
        if name in dirs:
            return os.path.join(root, name)
    return None

SRC = find_dir('msmarco_passage')       # works with or without the top folder thesis_data
assert SRC, 'attach the dataset (notebook settings > Add Input > Your Datasets > Thesis_dataset); /kaggle/input holds: ' + str(os.listdir('/kaggle/input'))
SRC = os.path.dirname(SRC)              # folder that contains msmarco_passage/ and train_triples/
# the attached dataset is network-backed and random reads from it are about 15 times slower (measured: 3.7 s/step instead of 0.2);
# copy it to local scratch first (about 10 s for 3.3 GB; /kaggle/temp is not kept between sessions and not counted in the 20 GB output)
LOCAL = '/kaggle/temp/thesis_data'
t0 = time.time()
shutil.copytree(SRC, LOCAL, dirs_exist_ok=True, ignore=shutil.ignore_patterns('desktop.ini'))
print('data copied from', SRC, 'to', LOCAL, 'in', round(time.time() - t0), 's')
DATA, TRIPLES = f'{LOCAL}/msmarco_passage/raw', f'{LOCAL}/train_triples'
RUNS = '/kaggle/working/thesis_runs/final'
os.makedirs(RUNS, exist_ok=True)
for p in (DATA, TRIPLES):
    print(p, os.path.isdir(p), sorted(os.listdir(p))[:12])

# hand-over: bring the runs of an earlier session (attached as input) back into the working folder
prev = find_dir('thesis_runs')
if prev and os.path.realpath(prev) != os.path.realpath('/kaggle/working/thesis_runs'):
    print('restoring earlier runs from', prev)
    subprocess.run(['cp', '-rn', prev + '/.', '/kaggle/working/thesis_runs/'], check=True)
    mk = '/kaggle/working/thesis_runs/_handover_marker.json'
    print('HANDOVER OK: earlier session found, marker', open(mk).read() if os.path.exists(mk) else 'MISSING (files restored, but no marker)')

try:
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret('GH_TOKEN')
except Exception:
    tok = None
url = REPO_URL.replace('https://', f'https://x-access-token:{tok}@') if tok else REPO_URL
if not os.path.isdir('/kaggle/working/repo'):
    r = subprocess.run(['git', 'clone', '--branch', 'main', url, '/kaggle/working/repo'], capture_output=True, text=True)
    print((r.stderr.replace(tok, '***') if tok else r.stderr)[-300:] or 'cloned'); r.check_returncode()
else:
    r = subprocess.run(['git', '-C', '/kaggle/working/repo', 'pull', '--ff-only'], capture_output=True, text=True); print((r.stdout + r.stderr).replace(tok or '\\\\0', '***')[-200:])
os.chdir('/kaggle/working/repo')
sys.path[:0] = ['/kaggle/working/repo/src', '/kaggle/working/repo/pilot']
COMMIT = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
print('repository at', COMMIT)
"""),
    ("code", """sh([sys.executable, '-m', 'pip', '-q', 'install', '-e', '.', 'pytrec_eval-terrier', 'safetensors', 'pyyaml', 'psutil', f'transformers=={TRANSFORMERS}'])
import torch, transformers, platform
assert torch.cuda.is_available(), 'No GPU: notebook settings > Accelerator'
print('python', platform.python_version(), '| torch', torch.__version__, '| transformers', transformers.__version__, '|', torch.cuda.get_device_name(0), '| GPUs', torch.cuda.device_count())
sh(['df', '-h', '/kaggle/working'])
cfg = open(CONFIG, encoding='utf-8').read()
if LR_OVERRIDE:
    import re; cfg = re.sub(r'^(\\s*lr:\\s*)\\S+', lambda m: m.group(1) + LR_OVERRIDE, cfg, count=1, flags=re.M)
CFG_PATH = '/kaggle/working/run_config.yaml'; open(CFG_PATH, 'w', encoding='utf-8').write(cfg)
BASE = ['python', 'scripts/run_experiment.py', '--config', CFG_PATH, '--data-root', DATA, '--triples-dir', TRIPLES, '--runs-root', RUNS, '--seed', str(SEED)]
"""),
    ("code", """if MODE == 'smoke':
    # 1) pipeline test with tiny N in a separate folder, on the real checkpoint of one student
    rc1 = sh(BASE + ['--smoke', '--task', 'C1:distilbert', '--smoke-steps', '20']); print('smoke exit', rc1)
    # 2) speed test: 300 steps of C1 DistilBERT in a separate folder (measured on Kaggle T4: about 70 s; Colab T4: about 0.22 s/step)
    txt = open(CFG_PATH, encoding='utf-8').read()
    import re
    txt = re.sub(r'^(\\s*train_steps:\\s*)\\d+', lambda m: m.group(1) + '300', txt, count=1, flags=re.M)
    open('/kaggle/working/speed.yaml', 'w', encoding='utf-8').write(txt)
    t0 = time.time()
    rc2 = sh(['python', 'scripts/run_experiment.py', '--config', '/kaggle/working/speed.yaml', '--data-root', DATA, '--triples-dir', TRIPLES,
              '--runs-root', '/kaggle/working/thesis_runs/speedtest', '--seed', str(SEED), '--task', 'C1:distilbert'])
    dt_s = time.time() - t0
    print('speed test exit', rc2, '|', round(dt_s), 's for 300 steps incl. start-up and 2 validations')
    # 3) write the hand-over marker: the next session (with this notebook's output attached) must print HANDOVER OK in the setup cell
    json.dump({'written': time.strftime('%Y-%m-%d %H:%M:%S'), 'commit': COMMIT[:8]}, open('/kaggle/working/thesis_runs/_handover_marker.json', 'w'))
    ok = (rc1 == 0 and rc2 == 0 and dt_s < 200)
    print('=' * 60); print('SMOKE + SPEED:', 'PASS' if ok else 'FAIL', '(speed limit 200 s; a first run on cold network data took 1111 s)')
    print('Next: Save Version > Save & Run All, then open a new session, attach this notebook\\'s output (Add Input > Notebook Output Files) and run the setup cell: it must print HANDOVER OK.')
"""),
    ("code", """if MODE == 'train':
    args = BASE[:]
    for t in TASKS:
        args += ['--task', t]
    rc = sh(args, budget_s=BUDGET_HOURS * 3600); print('exit', rc)
"""),
    ("code", """if MODE == 'eval':
    for d in sorted(glob.glob(f'{RUNS}/seed{SEED}/*/*')):
        if os.path.exists(f'{d}/run_summary.json'):
            sh(['python', 'scripts/evaluate_run.py', '--run', d, '--data-root', DATA, '--sets', 'dev-small', 'trec-dl-2019', 'trec-dl-2020'],
               budget_s=BUDGET_HOURS * 3600)
"""),
    ("markdown", "## Free space and status\nTrims `resume.pt` and duplicate model copies of FINISHED phases (the output limit is 20 GB), then lists the runs."),
    ("code", """if MODE in ('train', 'eval'):
    sh(['python', 'scripts/trim_run_storage.py', '--runs-root', '/kaggle/working/thesis_runs', '--apply'])
sh(['du', '-sh', '/kaggle/working/thesis_runs'])
for s in sorted(glob.glob('/kaggle/working/thesis_runs/*/seed*/*/*/run_summary.json')):
    j = json.load(open(s)); print(s.replace('/kaggle/working/thesis_runs/', ''), f"{j['params_total']:,} params, {j['train_seconds']/3600:.2f} h")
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
    return dict(cells=out, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")),
                nbformat=4, nbformat_minor=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="https://github.com/meselekebede/dr-compress.git")
    ap.add_argument("--out", default=str(Path(__file__).with_name("kaggle_run.ipynb")))
    a = ap.parse_args()
    Path(a.out).write_text(json.dumps(build(CELLS, a.repo_url), indent=1), encoding="utf-8")
    print(a.out, len(CELLS), "cells")


if __name__ == "__main__":
    main()
