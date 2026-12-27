# Real run on Kaggle: steps before and during (status 25 Dec 2026)

N = 50,000, lr 1e-5, warm-up 1,000, seed 42, no PROVISIONAL marker left. Repository `dr-compress` (public), `main`. One Kaggle session = one notebook version = at most 11 h (`BUDGET_HOURS`); a run stopped by the budget resumes exactly (verified 23 Dec). Free quota: 30 GPU-hours a week.

## A. Before the first real session (once)

1. **Repository.** `git push origin main` done by the user; the notebook clones `main`, so Cell 2 must print the commit you expect (git log on the laptop: `git rev-parse --short HEAD`).
2. **Upload the new notebook.** The Kaggle notebook `kaggle-run` still holds the old cells. Import `04_project/notebooks/kaggle_run.ipynb` (File > Import notebook, or paste the cells) so that it has the settings `FINAL` and `SMOKE_FULL`. Keep the same notebook name, so that the hand-over path stays `/kaggle/input/notebooks/<user>/kaggle-run/thesis_runs`.
3. **Notebook options (right-hand panel, Session options).** Accelerator: GPU T4 x2. Internet: On. Input: the dataset `thesis-dataset` attached. Persistence: files only.
4. **Full smoke test, about 30 minutes, about 0.5 GPU-h (nothing like it has run since the Colab test of 5 Dec, and the code and library versions have changed).** Cell 1: `MODE = 'smoke'`, `SMOKE_FULL = True`. Save Version > Save & Run All. Pass = `SMOKE + SPEED: PASS`, and `smoke exit 0 | 14 task(s)` in the log. 14 tasks cover C0 to C5, both levels, all four pairings (BERT and RoBERTa tokenisers, MiniLM 384-d). If it fails, send me the log; do not start training.
5. **Hugging Face warning (optional).** Add a secret `HF_TOKEN` (Add-ons > Secrets) to remove the "unauthenticated requests" warning. Not needed for the run.

## B. Every real session (same routine)

1. Open the notebook, **Cell 1**: `MODE = 'train'`, `FINAL = True`, `SEED = 42`, `BUDGET_HOURS = 11.0`, `TASKS = [...]` (the list for this session, from section D). Leave `LR_OVERRIDE = None`.
2. **Sessions after the first:** Add Input > Notebook Output Files > your `kaggle-run`, the latest version (this is the hand-over: all earlier models and checkpoints come back).
3. **Save Version > Save & Run All (Commit).** Not an interactive session. You can close the browser and the laptop.
4. **After 5 minutes, open the running log and check:**
   - `repository at <commit>` is the expected one.
   - The config line shows `train_steps: 50000` and `lr: 1.0e-5`, and there is **no** `WARNING: ... provisional`.
   - Sessions after the first: `HANDOVER: files restored` (the "no marker" wording is normal for real runs).
   - Training lines appear (`'step': 100, ...`), `sec_per_step` steady.
   If any of these fails, stop the version (square button) and send me the log.
5. **When it ends** (Complete): scroll to the end. Good = `exit 0` for every task, and `finished ...: N parameters, X h` lines; `1.5G /kaggle/working/thesis_runs`-style size under 20 GB. Stopped by the budget = `*** time budget of 11.0 h reached`: run the **same** `TASKS` again in the next session; it resumes.
6. **Send me the last 60 lines.** I record them in `docs/experiment_log.md` (hours, GPU, commit). Hours belong to the cost record, not to the results table.
7. **Do not** open the notebook interactively in parallel (it competes for the quota) and do not delete finished versions: their output is the only copy.

## C. Evaluation sessions

`MODE = 'eval'` (same routine, same hand-over). It evaluates every finished run on dev-small, TREC DL 2019 and 2020 from one encoding pass; finished sets are skipped, an interrupted retrieval resumes. About 2 h per student and about 4 h per teacher, so run it on one or two models' worth at a time (see section D) and keep each session under 11 h.

## D. Order and estimate (planning, not results; measured: DistilBERT 0.2237 s/step = 3.1 h per 50,000 steps and 2.0 h per full-collection evaluation; the others are pilot-based and may be up to 1.5 times higher)

| Session | MODE | TASKS | Estimate |
|---|---|---|---|
| 1 | train | `C0:bert` | 6 to 9 h |
| 2 | train | `C0:roberta` | 6 to 9 h |
| 3 | train | `C1:distilbert`, `C1:minilm` | about 5 to 7 h |
| 4 | train | `C2:bert:distilbert`, `C2:bert:minilm` (computes the BERT margins first, about 2 h) | about 8 to 10 h |
| 5 | train | `C2:roberta:distilbert`, `C2:roberta:minilm` (RoBERTa margins first) | about 8 to 10 h |
| 6 | train | `C3:distilbert:L1`, `C3:distilbert:L2`, `C3:minilm:L1`, `C3:minilm:L2` | about 4 to 6 h |
| 7 | train | `C4:bert:distilbert:L1`, `:L2`, `C4:bert:minilm:L1`, `:L2` | about 4 to 6 h |
| 8 | train | `C4:roberta:distilbert:L1`, `:L2`, `C4:roberta:minilm:L1`, `:L2` | about 4 to 6 h |
| 9 | train | `C5:bert:...` (4 tasks) | about 4 to 6 h |
| 10 | train | `C5:roberta:...` (4 tasks) | about 4 to 6 h |
| 11 to 14 | eval | all 28 models, in groups of at most 11 h | about 41 to 60 h in all |
| later | train | seeds 43 and 44 for `C1:distilbert` and `C2:bert:distilbert` (`SEED = 43`, then `44`) | about 16 h |

Total about 79 to 100 GPU-h for the 28 models, plus about 16 h for the replicates: about 4 to 5 weeks of free quota. Evaluate C0 and C1 first (after session 3) and look at the numbers before going on: teachers must be above the students, and the C0/C1 values must be plausible. Teachers' held-out loss every 10,000 steps tells whether they are still improving at 50,000 (reported, not hidden).

## D2. Teacher extension (closed 27 Dec 2026; see decisions.md)

The extension was tried once: `C0x:bert:100000` gave dev-small MRR@10 0.2903 against 0.2910 at 50,000 steps, so the rule stopped it. Teachers train for N = 50,000 like the students; no `C0x` run is planned. Order after session 3: see section D3.

## D3. Order from 27 Dec 2026

| Step | MODE | TASKS | Estimate |
|---|---|---|---|
| A | train | `C1:distilbert`, `C1:minilm` | about 5 to 6 h |
| B | eval | the two C1 runs | about 2 h each |
| C | train | `C2:bert:distilbert` (BERT margins first, about 2 h) | about 5 to 6 h |
| D | eval | C2 BERT -> DistilBERT | about 2 h |
| check | | C2 - C1 for DistilBERT, with the paired test; V2 for the pairing | |
| E | train | `C0:roberta`, only after the check and if at least 7 h of quota remain | 6 to 9 h |

### D2 note (27 Dec 2026)
The teacher extension (`C0x`) was run once for BERT-base and failed its rule; no further `C0x` runs are planned. Teachers train for N like the students.
