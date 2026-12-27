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

The notebook has six code cells, each with a heading above it. Run them top to bottom (Run All), only changing `MODE` in cell 1.

| Cell | What it does |
|---|---|
| 1 Settings | `MODE`, seed, time budget, tasks. The only cell you edit. |
| 2 Setup | finds and copies the data to local disk, restores an earlier session's runs, clones the repository |
| 3 Install | installs the packages, checks the GPU, writes the run configuration |
| 4 Smoke test | only when `MODE = 'smoke'`: pipeline test, speed test, prints `SMOKE + SPEED: PASS/FAIL` |
| 4b Budget test | only when `MODE = 'budget_test'`: stops a short run with a time budget, then resumes it (about 10 minutes) |\n| 4c Resume check | only when `MODE = 'resume_check'`: is a resumed run identical to an uninterrupted one? (about 20 minutes) |\n| 4d Curve | only when `MODE = 'curve'` (clean 100,000-step learning-curve run, about 7 h) or `'curve_eval'` (MRR@10 of its 50,000- and 100,000-step checkpoints and the N rule) |\n| 5 Train | only when `MODE = 'train'`: trains the `TASKS`, stops itself before the 12-hour limit |
| 6 Evaluate | only when `MODE = 'eval'` |
| (last) Status | trims finished phases, lists the runs and the disk use |

**Notebook settings (right-hand panel).** Accelerator: GPU T4 x2 (only one GPU is used). Internet: On. Input: your dataset `Thesis_dataset`.
The repository is public, so no token is needed.

**Hand-over between sessions.** Everything in `/kaggle/working/thesis_runs` is kept as the output of a saved version (Save Version > Save & Run All).
To continue in a later session: attach that notebook's output (Add Input > Notebook Output Files > the notebook), then run cell 2. It prints
`restoring earlier runs from ...` and, after a smoke test, `HANDOVER OK`. Every task then continues from its last checkpoint.
The output limit is 20 GB; the last cell trims finished phases.
"""),
    ("markdown", "## Cell 1: Settings (edit `MODE` here)"),
    ("code", """MODE = 'smoke'              # 'smoke' | 'budget_test' | 'resume_check' | 'curve' | 'curve_eval' | 'train' | 'eval'
SEED = 42
BUDGET_HOURS = 11.0         # a Kaggle batch run that exceeds 12 h loses its output; training stops cleanly before that
TRANSFORMERS = '5.24.0'     # PROVISIONAL version pin (decision log, 7 Dec 2026); the laptop must load Colab/Kaggle checkpoints identically
TASKS = ['C0:bert']         # tasks in dependency order; see python scripts/run_experiment.py --plan
CONFIG = 'configs/experiment.yaml'
LR_OVERRIDE = None          # e.g. '1e-5' for a development configuration; the final configuration carries the chosen value
FINAL = False               # True for the real run (MODE = 'train'): refuses to start while a PROVISIONAL marker remains in the configuration
SMOKE_FULL = False          # True: the smoke test runs one task of every kind (C0 to C5, both levels, all four pairings) with 20 steps each
"""),
    ("markdown", "## Cell 2: Setup (data copy, earlier runs, repository)"),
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
    print('HANDOVER OK, marker:', open(mk).read()) if os.path.exists(mk) else print('HANDOVER: files restored, but there is no marker (the earlier session was not a smoke test)')
else:
    print('HANDOVER: no earlier session attached (expected in the first session)')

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
    ("markdown", "## Cell 3: Install packages, check the GPU, write the run configuration"),
    ("code", """sh([sys.executable, '-m', 'pip', '-q', 'install', '-e', '.', 'pytrec_eval-terrier', 'safetensors', 'pyyaml', 'psutil', f'transformers=={TRANSFORMERS}'])
import torch, transformers, platform
assert torch.cuda.is_available(), 'No GPU: notebook settings > Accelerator'
print('python', platform.python_version(), '| torch', torch.__version__, '| transformers', transformers.__version__, '|', torch.cuda.get_device_name(0), '| GPUs', torch.cuda.device_count())
sh(['df', '-h', '/kaggle/working'])
cfg = open(CONFIG, encoding='utf-8').read()
if LR_OVERRIDE:
    import re; cfg = re.sub(r'^(\\s*lr:\\s*)\\S+', lambda m: m.group(1) + LR_OVERRIDE, cfg, count=1, flags=re.M)
CFG_PATH = '/kaggle/working/run_config.yaml'; open(CFG_PATH, 'w', encoding='utf-8').write(cfg)
BASE = ['python', 'scripts/run_experiment.py', '--config', CFG_PATH, '--data-root', DATA, '--triples-dir', TRIPLES, '--runs-root', RUNS, '--seed', str(SEED)] + (['--final'] if (FINAL and MODE == 'train') else [])
"""),
    ("markdown", "## Cell 4: Smoke test and speed test (`MODE = 'smoke'`)"),
    ("code", """if MODE == 'smoke':
    # 1) pipeline test with tiny N in a separate folder, on the real checkpoint of one student
    SMOKE_CHAIN = ['C0:bert', 'C0:roberta', 'C1:distilbert', 'C1:minilm', 'C2:bert:distilbert', 'C2:bert:minilm', 'C2:roberta:distilbert', 'C2:roberta:minilm',
                   'C3:distilbert:L1', 'C3:minilm:L2', 'C4:bert:distilbert:L1', 'C4:roberta:minilm:L2', 'C5:bert:minilm:L1', 'C5:roberta:distilbert:L2']
    smoke_tasks = SMOKE_CHAIN if SMOKE_FULL else ['C1:distilbert']
    rc1 = sh(BASE + ['--smoke'] + [x for t in smoke_tasks for x in ('--task', t)] + ['--smoke-steps', '20']); print('smoke exit', rc1, '|', len(smoke_tasks), 'task(s)')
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
    shutil.rmtree('/kaggle/working/thesis_runs/speedtest', ignore_errors=True); shutil.rmtree(f'{RUNS}/_smoke', ignore_errors=True)   # test files are not needed later (about 3 GB)
    print('=' * 60); print('SMOKE + SPEED:', 'PASS' if ok else 'FAIL', '(speed limit 200 s; a first run on cold network data took 1111 s)')
    print('Next: Save Version > Save & Run All, then open a new session, attach this notebook\\'s output (Add Input > Notebook Output Files) and run cell 2 (Setup): it must print HANDOVER OK.')
"""),
    ("markdown", "## Cell 4b: Budget stop and resume test (`MODE = 'budget_test'`)"),
    ("code", """if MODE == 'budget_test':
    # C1 DistilBERT, 2,000 steps, in its own folder. Run 1 is stopped by a 300 s budget (after the checkpoint at step 1,000, before step 2,000),
    # run 2 must resume from that checkpoint and finish. This is what a 12-hour BERT run does at the 11-hour budget.
    import re
    txt = open(CFG_PATH, encoding='utf-8').read()
    txt = re.sub(r'^(\\s*train_steps:\\s*)\\d+', lambda m: m.group(1) + '2000', txt, count=1, flags=re.M)
    open('/kaggle/working/bt.yaml', 'w', encoding='utf-8').write(txt)
    BT_ROOT = '/kaggle/working/thesis_runs/budgettest'
    shutil.rmtree(BT_ROOT, ignore_errors=True)
    cmd = ['python', 'scripts/run_experiment.py', '--config', '/kaggle/working/bt.yaml', '--data-root', DATA, '--triples-dir', TRIPLES,
           '--runs-root', BT_ROOT, '--seed', str(SEED), '--task', 'C1:distilbert']
    print('--- run 1: stopped by a 300 s budget'); rc1 = sh(cmd, budget_s=300)
    print('--- run 2: must print "resumed at step 1000" (or a later multiple of 1,000) and finish'); rc2 = sh(cmd)
    summ = glob.glob(f'{BT_ROOT}/seed*/*/C1/run_summary.json')
    ok = bool(summ) and rc2 == 0
    print('=' * 60); print('BUDGET STOP + RESUME:', 'PASS' if ok else 'FAIL', '(also check that run 2 printed "resumed at step")')
    shutil.rmtree(BT_ROOT, ignore_errors=True)
"""),
    ("markdown", "## Cell 4c: Is a resumed run identical to an uninterrupted one? (`MODE = 'resume_check'`)"),
    ("code", """if MODE == 'resume_check':
    # Run A: C1 DistilBERT, 2,000 steps, uninterrupted. Run B: the same, stopped by a 300 s budget after its step-1,000 checkpoint and resumed.
    # Same configuration, seed and data, so any difference comes from the resume (or from GPU nondeterminism, which run A cannot separate from it:
    # see the note printed at the end). Learning rate is the one in the configuration file (not the final one): only the comparison matters.
    import re
    txt = open(CFG_PATH, encoding='utf-8').read()
    txt = re.sub(r'^(\\s*train_steps:\\s*)\\d+', lambda m: m.group(1) + '2000', txt, count=1, flags=re.M)
    open('/kaggle/working/rc.yaml', 'w', encoding='utf-8').write(txt)
    def cmd_for(root):
        return ['python', 'scripts/run_experiment.py', '--config', '/kaggle/working/rc.yaml', '--data-root', DATA, '--triples-dir', TRIPLES,
                '--runs-root', root, '--seed', str(SEED), '--task', 'C1:distilbert']
    RA, RB = '/kaggle/working/thesis_runs/resume_A', '/kaggle/working/thesis_runs/resume_B'
    for r in (RA, RB):
        shutil.rmtree(r, ignore_errors=True)
    print('--- run A: uninterrupted'); sh(cmd_for(RA))
    print('--- run B, part 1: stopped by a 300 s budget'); sh(cmd_for(RB), budget_s=300)
    print('--- run B, part 2: resumes'); sh(cmd_for(RB))
    def rows(root):
        f = glob.glob(f'{root}/seed*/distilbert/C1/phase1/log.jsonl')[0]
        return [json.loads(l) for l in open(f) if l.strip()]
    A, B = rows(RA), rows(RB)
    va = {r['step']: r['valid'] for r in A if 'valid' in r}; vb = {r['step']: r['valid'] for r in B if 'valid' in r}
    ta = {r['step']: r['loss'] for r in A if 'loss' in r}; tb = {r['step']: r['loss'] for r in B if 'loss' in r}
    print('=' * 60)
    for st in sorted(set(va) & set(vb)):
        print(f"step {st}: valid loss A {va[st]['loss']:.6f}  B {vb[st]['loss']:.6f}  diff {vb[st]['loss'] - va[st]['loss']:+.2e}   acc A {va[st]['acc']:.4f} B {vb[st]['acc']:.4f}")
    for st in (1100, 1500, 2000):
        if st in ta and st in tb:
            print(f"step {st}: train loss (mean of the last 100) A {ta[st]:.6f}  B {tb[st]:.6f}  diff {tb[st] - ta[st]:+.2e}")
    d2 = abs(vb[2000]['loss'] - va[2000]['loss']) if 2000 in va and 2000 in vb else None
    print('RESUME CHECK:', 'IDENTICAL (diff < 1e-6): resuming is exact' if d2 is not None and d2 < 1e-6 else f'DIFFERENT (valid-loss diff at step 2000 = {d2}): a resume changes the result slightly; record it as a limit',
          '| note: if A and B differ, run A twice would show whether plain GPU nondeterminism alone does it')
    for r in (RA, RB):
        shutil.rmtree(r, ignore_errors=True)
"""),
    ("markdown", "## Cell 4d: Clean learning-curve run and the rule for N (`MODE = 'curve'`, then `MODE = 'curve_eval'`)"),
    ("code", """CURVE_ROOT = '/kaggle/working/thesis_runs/curve'
CURVE = f'{CURVE_ROOT}/seed{SEED}/distilbert/C1/phase1'
if MODE == 'curve':
    # C1 DistilBERT, 100,000 steps, validation every 10,000, at the settled learning rate (configuration file), from step 0 with the settled warm-up.
    # Stops itself at the time budget; run it again (with the earlier output attached) to continue. Checkpoints model_step50000 and model_step100000 are kept.
    txt = open(CFG_PATH, encoding='utf-8').read()
    assert 'valid_every' not in txt and 'training:\\n' in txt
    txt = txt.replace('training:\\n', 'training:\\n  valid_every: 10000\\n', 1)
    open('/kaggle/working/curve.yaml', 'w', encoding='utf-8').write(txt)
    print([l for l in txt.splitlines() if l.strip().startswith(('lr:', 'warmup_steps:', 'train_steps:', 'valid_every:'))])
    rc = sh(['python', 'scripts/run_experiment.py', '--config', '/kaggle/working/curve.yaml', '--data-root', DATA, '--triples-dir', TRIPLES,
             '--runs-root', CURVE_ROOT, '--seed', str(SEED), '--task', 'C1:distilbert'], budget_s=BUDGET_HOURS * 3600)
    print('exit', rc)
    if os.path.exists(f'{CURVE}/log.jsonl'):
        for l in open(f'{CURVE}/log.jsonl'):
            if '"valid"' in l:
                j = json.loads(l); print(f"step {j['step']:>7,}  valid loss {j['valid']['loss']:.4f}  acc {j['valid']['acc']:.4f}  margin {j['valid']['margin']:.3f}")
"""),
    ("code", """if MODE == 'curve_eval':
    import numpy as np
    from dr_compress import stats, evaluate
    for ck in ('model_step50000', 'model_step100000'):
        assert os.path.isdir(f'{CURVE}/{ck}'), f'{ck} missing: finish MODE = curve first'
        if not os.path.exists(f'{CURVE}/{ck}/eval/dev-small_metrics.json'):
            print('evaluating', ck); print(ck, 'exit', sh(['python', 'scripts/evaluate_run.py', '--run', f'{CURVE}/{ck}', '--data-root', DATA, '--sets', 'dev-small'], budget_s=BUDGET_HOURS * 3600))
    MARGIN = 0.005    # fixed on 23 Dec 2026 BEFORE any MRR@10 of these checkpoints existed (decisions.md); advisor to confirm
    qrels = evaluate.load_qrels(f'{DATA}/qrels.dev.small.tsv')
    def run_of(ck):
        z = np.load(f'{CURVE}/{ck}/eval/dev-small_top1000.npz')
        return evaluate.run_from_arrays(z['qids'], z['scores'], z['pids'])
    a = stats.per_query_scores(run_of('model_step100000'), qrels, 'MRR@10'); b = stats.per_query_scores(run_of('model_step50000'), qrels, 'MRR@10')
    r = stats.compare(a, b)
    print(f"MRR@10  100k: {r['mean_a']:.4f}   50k: {r['mean_b']:.4f}   difference (100k - 50k): {r['diff']:+.4f}   95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]   p = {r['p_randomization']:.4f}   n = {r['n_queries']}")
    print('RULE:', 'N = 100,000 (gain >= MARGIN)' if r['diff'] >= MARGIN else 'N = 50,000 (gain < MARGIN)', f'| MARGIN = {MARGIN}')
    json.dump(r, open(f'{CURVE}/n_decision.json', 'w'), indent=1, default=float)
"""),
    ("markdown", "## Cell 5: Training (`MODE = 'train'`)"),
    ("code", """if MODE == 'train':
    if not FINAL: print('WARNING: FINAL = False, so this run is exploratory and is not accepted as a result')
    args = BASE[:]
    for t in TASKS:
        args += ['--task', t]
    rc = sh(args, budget_s=BUDGET_HOURS * 3600); print('exit', rc)
"""),
    ("markdown", "## Cell 6: Evaluation (`MODE = 'eval'`)"),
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
    ("markdown", "## Cell 7: Export of this session\nOne small zip with only what this session added (`/kaggle/working/session_export/session_<stamp>.zip`, outside `thesis_runs`). Download only this file; the log prints its SHA-256 for checking the download."),
    ("code", """if MODE in ('train', 'eval'):
    sh(['python', 'scripts/export_session.py'])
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
