# Experiment log
One entry per run, including failures: date, config, commit, outcome, reason if discarded.

## 2026-11-11: Colab setup and cost measurement (run id pilot_cost_20261111) -- EXPLORATORY, SMOKE=True
- Data export OK: collection.tsv 8,841,823 passages (assert passed), 3,047,540,622 bytes, SHA-256 db248beb8fd99883adbecae67352787f2b60a1ade4c2d78d639d8cdfade73be9; dev-small 6,980 queries, 7,437 qrels rows. ir_datasets 0.6.3. MANIFEST.json on Drive.
- Environment: Tesla T4 (15 GB), 2 vCPU, 12.7 GB RAM, Python 3.13, torch 2.14.1+cu130, transformers 5.22.1.
- SMOKE run (5 steps, 2 warm-up; step times indicative only). Batch 32, q 32, p 128, fp16, T4:
  | model | params (M, incl. embeddings) | s/step | peak GPU GB | passages/s (encode) |
  | bert-base-uncased | 108.9 | 0.364 | 5.4 | 647 |
  | roberta-base | 124.1 | 0.377 | 5.6 | 628 |
  | distilbert-base-uncased | 66.4 | 0.196 | 2.9 | 1073 |
  | MiniLM-L6-H384 | 22.6 | 0.088 | 1.3 | 1476 |
- Encoding the 8.84M collection (lower bound): BERT 3.8 h, RoBERTa 3.9 h, DistilBERT 2.3 h, MiniLM 1.7 h.
- TODO: rerun with SMOKE=False (30 steps) to confirm.

## 2026-11-11 (later): cost measurement rerun, SMOKE=False (30 steps, 10 warm-up), same T4, same run folder (cost_results.json overwritten; smoke figures above are superseded)
| model | s/step median (p90) | peak GPU GB | passages/s | 100k steps | encode 8.84M |
| bert-base-uncased | 0.447 (0.456) | 5.4 | 534 | 12.4 h | 4.6 h |
| roberta-base | 0.429 (0.440) | 5.6 | 600 | 11.9 h | 4.1 h |
| distilbert-base-uncased | 0.215 (0.219) | 2.9 | 857 | 6.0 h | 2.9 h |
| MiniLM-L6-H384 | 0.085 (0.086) | 1.3 | 1208 | 2.4 h | 2.0 h |
Encoding throughput was 10-20% lower than in the smoke run on the same GPU type, so session-to-session variation of that size should be expected. Lower bounds (no evaluation, checkpointing, restarts, data loading). 100k steps is a placeholder.
Rough budget (assumes pruned model costs ~half its student; one seed, 2 levels): Pair A ~42 h training + ~19 h encoding; Pair B ~24 h + ~14 h; total ~100 GPU-hours.

## 2026-11-24: environment set-up files written (no experiment run)
- Added `scripts/check_env.py`, `scripts/setup_laptop.ps1`, `docs/environment.md`, `docs/reference/env_colab_cost_20261111.json`; `requirements.txt` pinned to the Colab training versions (transformers 5.22.1, tokenizers 0.23.3, safetensors 0.8.0, ir_datasets 0.6.3, ir_measures 0.4.3, pytrec_eval-terrier 0.5.11); Drive root read from `configs/paths.yaml` / `DR_DRIVE_ROOT` (Drive letter changed from G: to H:).
- Tested ONLY in the Claude Linux sandbox (Python 3.13, torch 2.14.1 with CUDA wheels, transformers 5.22.1, synthetic dev files): `check_env.py` reports 0 FAIL, 2 WARN there, and a missing data directory gives FAIL with exit code 1; `pytest` 2 passed. NOT yet run on the laptop; laptop Python version, torch CPU build and hardware are unrecorded.
- H:\My Drive\Thesis\thesis_runs contains only `pilot_cost_20261111`; thesis_data contains the collection and dev-small files only (no training queries, qrels or top-1000 lists yet).

## 2026-11-24 (later): first laptop environment check (env_laptop_20261124T132925Z) -- NOT a timing run
- Windows 11 (build 10.0.26300), Intel Core i7-10610U (4 cores / 8 threads, base 1.80 GHz), 15.78 GB RAM, 505 GB free, plugged in (battery 95%), power scheme "Balanced". Python 3.12.10 (Colab: 3.13.16). torch 2.14.1+cpu (pinned version was available), transformers 5.22.1, tokenizers 0.23.3, safetensors 0.8.0, numpy 2.5.5, psutil 7.2.2, faiss-cpu 1.16.0, ir_datasets 0.6.3, ir_measures 0.4.3, pytrec_eval-terrier 0.5.11. torch threads defaulted to 4. No CUDA device. Git commit f175488 (working tree had uncommitted new files).
- check_env: 0 FAIL, 1 WARN. WARN: only 1.6 GB RAM available of 15.8 GB because other programs were open; this must be cleared before timing runs and memory measurements.
- pytest: 2 passed. Dev queries 6,980 and qrels 7,437 verified; collection.tsv present (2.84 GiB = 3,047,540,622 bytes).
- Fixes made after this run: the collection size check compares exact bytes (the first message mixed GiB and GB); env_log marks the commit as "+uncommitted" when the tree is dirty.
- Network note: package downloads ran at 17 kB/s to 3 MB/s; model checkpoints should be downloaded once and cached before timing.
- Open: Windows power mode (Best performance) cannot be detected by the script; frequency and thermal behaviour not yet characterised.

## 2026-11-24 (evening): training-triples sampler written, NOT run on real data
- Written: `scripts/make_train_triples.py` (stream top-1000 once, seeded sampling, validation hold-out, MD5 check against the ir_datasets registry, manifest with SHA-256), 5 unit tests on a synthetic fixture, all passing in the sandbox (they cover determinism, negatives never being positives, validation queries disjoint from training, equal use of records, a different seed giving a different result, rejection of a file not grouped by query, and a fatal MD5 mismatch), and the Colab notebook generator.
- Not verified: the real download, the MD5 values on the real files, the run time, whether the real top-1000 file is grouped by query, and how many training queries are missing from it.
- Next: run `train_triples_colab.ipynb` on Colab (CPU runtime); record time, shortfall and manifest in this log.

## 2026-11-25: first Colab run of the sampler failed; fixed
- Result: "top-1000 file is not grouped by query (qid 825543 reappears)". The script stopped before writing outputs. This is an observation about the real file that the synthetic fixture could not show.
- Fix: order-independent hash-based sampling (see decisions.md, 25 Nov). 6 tests pass. Not yet re-run on Colab.
- 25 Nov, 08:14: the user saw no output for 10 minutes. Cause: the script printed nothing while streaming (my design flaw); the GPU is not used because the step is CPU- and network-bound (the notebook says a CPU runtime is enough). Added progress lines (lines, GB downloaded, elapsed, ETA) every 5 million lines.

## 2026-11-25 (Colab, CPU): training triples generated -- seed 42, run time 1,814.5 s (30.2 min)
- All three downloads matched the registry MD5 and byte sizes (top-1000 11,519,984,492 bytes; qrels 10,589,532; queries 18,882,551). Outputs on Drive: `thesis_data/train_triples/` (train_triples_seed42.tsv 3,188,986 rows, valid_triples_seed42.tsv 531 rows, valid_qids_seed42.txt 500 qids, queries.train.tsv, MANIFEST_train_triples.json). SHA-256 values are in the manifest.
- Facts about the file: 478,002,393 lines; 478,002,243 query blocks, so consecutive lines almost never share a query (the file is effectively shuffled). qrels: 532,761 records over 502,939 queries (matches Chapter 3).
- Shortfall: 1,793 queries (0.36%) had no usable candidate (1,791 training, 2 validation), so 3,188,986 of 3,200,000 training triples were produced (11,014 missing, 0.34%). The script does not distinguish "query absent from the top-1000 file" from "only positives in its list"; the cause is not established.
- Checks on the output (my analysis of the files): 500,648 distinct training queries, no overlap with the 498 validation queries that have triples; every (query, positive) pair used 6 to 12 times (mean 6.01); no triple has negative equal to positive (candidate-list check against qrels was done inside the script); 8,123 exact duplicate triples (0.25%), from queries with more draws than candidates; at most 43 draws for one query.
- Not checked: whether sampled negatives are relevant but unlabelled (a stated limit); the negatives were not compared with the qrels outside the script.

## 2026-11-25 (later): core library written and tested on CPU; nothing run on GPU or real data
- New code: `src/dr_compress/{data,modeling,losses,retrieval}.py`, `scripts/diagnose_missing_candidates.py`, notebooks `diagnose_missing_candidates_colab.ipynb` and `eval_validation_colab.ipynb` (generated). 20 tests pass in the Linux sandbox on a tiny random BERT and synthetic files: byte-offset reads incl. non-ASCII, id == line checks, fixed-order batches, embedding normalisation and padding invariance, loss values against hand computation, teacher margins independent of batch size, streamed search equal to brute force for different chunk sizes (near-ties at the cut-off allowed), resume after interruption, 6 sampler tests, 1 diagnostic test.
- NOT tested: GPU/fp16 paths, the real collection, the real model, Colab. The first run of `eval_validation_colab.ipynb` is the real test; expect small fixes.
- The diagnostic for the 1,793 queries without candidates has not been run (about 30 minutes on Colab CPU).

## 2026-11-25 (afternoon): diagnosis of the 1,793 queries without candidates (Colab CPU run, user-reported output)
- Of 1,793 missing queries, 1,706 are absent from `top1000.train.txt` and 87 have only their own labelled positives in their list; none is of another kind.
- The file: 501,233 of 502,939 qrels queries have lines; no query in the file lacks a label; lines per query min 1, median 1000, max 1001; 30,097 queries have fewer than 1,000 lines and 6 have more than 1,000 (probably repeated lines; not checked).
- Not established: why the maintainers' file lacks 1,706 queries, and whether those queries differ systematically (only 10 example ids were reported; low ids for absent, high ids for only-positives, too few to say anything). The full diagnosis JSON is on Drive (`train_triples/DIAGNOSIS_missing_candidates.json`).
- Chapter 3 "Training data" paragraph updated with these numbers (backup `chapter3.tex.bak8`). Not yet recompiled.

## 2026-11-26: evaluation validation run (Colab T4, full collection) -- scored on CPU from the saved run
- Run: `sebastian-hofstaetter/distilbert-dot-margin_mse-T2-msmarco`, CLS pooling, unnormalised dot product, max lengths 32/200, fp16 autocast for passages, 8,841,823 passages in 50,000-passage chunks, top-1000 per query, 6,980 dev-small queries. 174.1 min in one session at about 845 passages/s (Tesla T4, torch 2.14.1+cu130). The Colab GPU quota ran out before Section 4, so the saved run (`top1000_dev_small.npz` on Drive) was scored with `scripts/score_run_npz.py` on a CPU.
- Result (trec_eval tie-break): MRR@10 0.3286, nDCG@10 0.3859, Recall@100 0.8443, Recall@1000 0.9563. Published (model card): MRR@10 0.323 (difference +0.0056), Recall@1000 0.957 (difference -0.0007). Pre-registered tolerance 0.010: both within it. Agreement with pytrec_eval: <= 1.1e-15 on all four metrics. Verdict: PASS (see docs/reference/eval_validation_20261125_results.json).
- The first scoring (ascending-docid ties) gave MRR@10 0.3285 and nDCG@10 0.3858 and failed the 1e-6 rule on nDCG@10 (diff 1.0e-4); see decisions.md for the cause and the convention adopted.
- Interpretation (mine): the evaluation pipeline reproduces the published numbers for this one model within 0.006 MRR@10; the small positive MRR gap may come from lengths, fp16, the query set or the card's own protocol, which the card does not state; it was not investigated further. Cost datum: DistilBERT at length 200 needs about 2.9 h to encode the collection on a T4.
- NOT shown: that the pipeline is right for other architectures (BERT, RoBERTa, MiniLM, pruned models); the model-card reference, not the paper table, was used.

## 2026-11-26 (later): training loop tests; test-suite weakness found and fixed
- Found: with transformers 5.22.1, `BertTokenizerFast(vocab_file=...)` silently ignores the file, so every word became [UNK] in my toy tests. The earlier tests of `test_core.py` therefore ran on near-identical embeddings (they passed, but weakly). The real validation run is not affected (it uses the published tokenizer). Fixed by building the toy tokenizer from a vocabulary dict, with a guard assertion that words do not map to [UNK]; all earlier tests still pass with real tokens.
- `tests/test_train.py` (5 tests, CPU, tiny BERT): loss falls on a toy task; an interrupted run resumed from its rolling checkpoint ends with the same weights as an uninterrupted run (with dropout, so RNG restore is exercised); the half-way checkpoint is written and reloads to identical embeddings; the second phase continues the stream with its own warm-up; Margin-MSE loss is zero when teacher = student and lr = 0. 28 tests pass in the sandbox in total.
- NOT tested: GPU/fp16/GradScaler, throughput with real data (the prefetch thread may or may not keep a T4 busy), real models, memory at batch 32 with lengths 32/128, checkpoint size and speed on Drive.

## 2026-12-01
- Code written and tested in the sandbox (tiny random BERT and DistilBERT): prune.py, benchmark.py, config.py, cpu_sweep.py; 61 tests pass in total. NOT tested: real checkpoints, Windows memory counters, the laptop, effectiveness after pruning.
- The pruning gradient was checked against a finite difference on a tiny model (one head); head and neuron removal were checked to equal masking.

## 2026-12-01/02: CPU sweep on the laptop (EXPLORATORY, random weights, timing only)
- Files: logs/cpu_sweep_*.jsonl (first run, fixed order, single round: kept as a record, not used), logs/cpu_sweep2_*.jsonl (5 shuffled rounds, 300 repeats). Power mode overlay: Best performance (GUID ded574b5..., label unverified); 2 x 16 GB at 2400 MT/s; 19.4 GB free RAM at the start.
- 4 threads: stable (spread between rounds under 5% after round 0, p95/median 1.10). 1 thread: unstable (p95/median 1.3-1.5, round means 0.79-1.32 of the config median).
- Round 0 was faster than later rounds (4 threads: 0.83 MiniLM, 0.96 DistilBERT of the median). The first point of the MiniLM run (4 layers, 4 threads) took 3.8 ms against 7.1-9.7 ms later. Likely CPU burst speed versus sustained speed; NOT proven (no frequency or temperature trace).
- Sessions differ in absolute time: DistilBERT full model at 4 threads 15.7 ms (first sweep), 26.4 ms (second); MiniLM 9.3 vs 12.9 ms (smoke test 6.8 ms). Only comparisons within one session are valid; the cause of the difference between sessions is unexplained.
- Medians at 4 threads (second sweep), DistilBERT / MiniLM: full 26.4 / 12.9 ms; layers 5,4,3,2,1: 22.1, 17.8, 13.5, 9.3, 5.0 / 10.9, 8.9, 6.9, 4.9, 2.9 ms; FFN 75, 50, 25% kept: 23.0, 20.0, 16.7 / 11.9, 10.9, 10.0 ms; heads 9, 6, 3 kept: 24.9, 23.4, 21.7 / 12.5, 10.0, 11.6 ms. Peak process memory 0.45-0.80 GB for all points.
- Added afterwards: calibration probe before and after each point, --pin, --burn-in-seconds (written and tested on tiny models in the sandbox only; not yet run on the laptop).

## 2026-12-02 cpu_sweep3 (pinned, 600 s burn-in, 5 rounds, 300 repeats; logs/cpu_sweep3_{distilbert,minilm}.jsonl)
- 1 thread: usable. Within one process p95/median ~1.1, but the same configuration differs by up to ~40% between processes (e.g. DistilBERT full model 28.2 ms in rounds 1-3, 40.2 and 39.7 ms in rounds 0 and 4; probe shows two states ~28 and ~39 ms). Median ratios to the baseline are therefore unreliable (MiniLM 5 layers gave 1.19 of the 6-layer cost); the minimum over rounds is clean and linear in depth.
- Min-over-rounds, 1 thread, latency relative to the full student. DistilBERT: 1L 0.18, 2L 0.34, 3L 0.50, 4L 0.67, 5L ~0.83; FFN 768 ~0.55; heads 3 ~0.78. MiniLM: 1L 0.17, 2L 0.37, 3L 0.57, 4L 0.68, 5L 0.92; FFN 384 ~0.66; heads 3 ~0.80.
- 4 threads: NOT usable. Full DistilBERT 24 ms in round 0, then 101-120 ms; four-thread latency exceeds one-thread latency. Pinned to logical CPUs 0,2,4,6 (distinct cores). Cause not established (power/thermal limit under multi-core load and background sync are candidates, unverified).

## 2026-12-24 (Kaggle T4): clean learning curve and MRR@10 of two checkpoints (development, not a result)
- Commit 0920b26. C1 DistilBERT, seed 42, lr 1e-5, warm-up 1,000, 100,000 steps from step 0, validation every 10,000 steps: 22,476 s (6.24 h), 0.2237 s/step; final valid loss 0.0949, acc 0.9727, margin 7.907. Step-10,000 validation equals the clean Colab 4b run to the printed digits.
- `curve_eval` (Kaggle version 4, same commit): full-collection dev-small, 6,980 queries, cross-check ok. model_step50000: MRR@10 0.2854, nDCG@10 0.3390, Recall@100 0.8006, Recall@1000 0.9350 (7,167 s). model_step100000: 0.2879, 0.3415, 0.8061, 0.9391 (7,157 s). Difference +0.0024, 95% CI [-0.0027, +0.0075], p = 0.3454. Rule: N = 50,000.
- Peak output 1.7 GB. Not a result of the study; used only to fix N (decisions.md, 25 Dec 2026).

- Archived 25 Dec 2026 at `H:\My Drive\Thesis\thesis_runs\dev\curve_kaggle_2026-12-24\` (both logs, `seed42/distilbert/C1/` with `final/`, `phase1/model_step50000`, `model_step100000`, their `eval/dev-small_*`, `n_decision.json`, `run_manifest_seed42.json`). Checked against the decision log: metrics, n_decision (diff 0.0024445, CI [-0.0027159, +0.0075100], p 0.34538, dz 0.0113), train time 22,459 s, peak GPU 2.86 GB, pytrec_eval cross-check differences below 2e-15. SHA-256 of `phase1/n_decision.json`: d42fdbe8813d84dabe311fae96a402fde8054fe4cbabc8d76da1e8b2073f67be. The run manifest says `final: false` with one PROVISIONAL item (N), as intended for this development run.

## 25 December 2026: Kaggle real run, session 1 (C0:bert), FINISHED

- Task `C0:bert`, `FINAL=True`, seed 42, notebook `kaggle_run9566d17e76`, commit 5067c9a. Exit 0.
- Output: `final/seed42/bert/C0` with `run_summary.json`: 108,891,648 parameters (matches the measured count), 6.00 h (21,606 s of training), about 0.43 s/step at 1e-5 constant rate (pilot: 0.447 s).
- Last step 50,000: training loss 0.0821 (noisy: 0.067 to 0.095 over the last 1,000 steps); held-out (531 examples): loss 0.1103, accuracy 0.9648, margin 7.68.
- Notebook deleted the optimiser state and the duplicate step-50000 folder (1.62 GB); `/kaggle/working/thesis_runs` is 417 MB.
- Not yet done: MRR@10 of C0 on dev-small (check V1 of Chapter 3), backup of the output off Kaggle, session 2 (`C0:roberta`).
- Observation, not a result: the held-out loss of C0 (0.1103) is higher than that of the C1 DistilBERT development run at 50,000 steps (0.0951). Held-out loss varied by about 9% between neighbouring points on 531 examples, so this is not interpreted; MRR@10 decides.

## 25 December 2026 (evening): Kaggle eval session, C0:bert (retrieval over the full collection)

- `MODE = 'eval'`, seed 42, one model (C0 BERT-base), 8,841,823 passages encoded and searched in 13,716 s (3.81 h). Cost record, not a result.
- dev-small (6,980 queries, cross-check with the reference implementation ok): MRR@10 0.2910, nDCG@10 0.3440, Recall@100 0.8039, Recall@1000 0.9355.
- TREC DL 2019 (43 queries): MRR@10 0.7868, nDCG@10 0.6060, Recall@100 0.4936, Recall@1000 0.7081. TREC DL 2020 (54 queries): MRR@10 0.7665, nDCG@10 0.6017, Recall@100 0.5971, Recall@1000 0.7598. (Secondary, no decision; cross-check not run for these sets.)
- Teacher checks of Chapter 3 (observations; the decision is the student's, with the advisor):
  - V1 (plausible for a BERT-base dual encoder; reference 32.47 from the literature, not a target): 0.2910 is 0.034 below that reference. Plausible for this short training (50,000 steps, one hard negative, constant rate 1e-5) but lower than the reference; not a defect found.
  - V2 (teacher exceeds the directly trained student by more than its variability): the development-run C1 DistilBERT at 50,000 steps had dev-small MRR@10 0.2854. Difference 0.0056, about the observed half-width of the test (0.0051); seed variability not yet measured. V2 is therefore **not shown** for pairing A. The final C1 DistilBERT (session 3) is the comparison that counts.
- Output of this session is in the Kaggle notebook version; to be downloaded and archived (eval/ folder under `final/seed42/bert/C0`).

## 26 December 2026: Kaggle session, C0x:bert:100000 (teacher extension), FINISHED

- Task `C0x:bert:100000` (commit 9b56fee, transformers 5.24.0, Tesla T4), notebook version #4, input = the evaluation version of `kaggle-run9566d17e76`. Exit 0. Steps 50,000 to 100,000 from the saved weights of C0, new optimiser, new 1,000-step warm-up (lr 1e-6 at step 50,100, 1e-5 from 51,000). About 0.416 s/step.
- Output: `final/seed42/bert/C0_100000`, 108,891,648 parameters; `run_summary.json` says 11.80 h in total (6.00 h of C0 plus this phase, about 5.8 h). Folder `thesis_runs` 914 MB.
- Held-out (531 examples, contrastive loss / accuracy / mean margin): 50k 0.1103 / 0.9648 / 7.68 (first session); 60k 0.1119 / 0.9629 / 7.87; 70k 0.1025 / 0.9668 / 7.77; 90k 0.0973 / 0.9688 / 8.01; 100k 0.0984 / 0.9629 / 8.08. Training loss fell from about 0.082 (step 50k) to about 0.058 (steps 95k to 100k). Noise between neighbouring held-out points is about 9%, so only the difference between 50k and 90k to 100k (about 11%) hints at a change; MRR@10 decides.
- Note: 100,000 steps x 32 is 3.2 M examples, a little above the 3,188,986 triples; only the last 344 batches repeat training rows.
- Not yet done: evaluation of C0_100000 on dev-small / TREC (3.8 h) and the 0.005 rule against 0.2910; download and archive of this output.

## C0_100000 evaluation (Kaggle, session finished 27 Dec 2026, 13,033 s)
- Run `seed42/bert/C0_100000` (BERT-base, 100,000 steps in total, 11.80 h cumulative), full collection (8,841,823 passages, 12,922 s): dev-small MRR@10 0.2903, nDCG@10 0.3448, Recall@100 0.8069, Recall@1000 0.9395 (6,980 queries, cross-check ok). TREC DL 2019: MRR@10 0.8295, nDCG@10 0.6300. TREC DL 2020: MRR@10 0.7851, nDCG@10 0.6112.
- Rule outcome: gain over C0 at 50,000 steps = -0.0007 < 0.005; the longer teacher is not kept. Teacher = C0 (50,000 steps, MRR@10 0.2910).
- Note: the first version #5 log excerpt seen at 78 s showed only the cached C0 numbers; the session was still evaluating. The result above is the finished log.

## C1:distilbert and C1:minilm (Kaggle notebook kaggle_runf6158e0423, version #2, 27 Dec 2026)
- Commit 9d83777 (docs-only commit 683827c not yet pushed at the time), transformers 5.24.0, torch 2.11.0+cu130, Tesla T4 (one of two used), seed 42, N = 50,000, batch 32, lr 1e-5, warm-up 1,000, `valid_every` 10,000. Both tasks exit 0. Whole session 15,865 s (4.41 h wall clock); `thesis_runs` 1.7 GB after trimming.
- C1 DistilBERT (66,362,880 parameters): 3.05 h training, 0.218 s/step. Held-out loss at 10k/20k/30k/40k/50k steps: 0.1202, 0.1079, 0.1005, 0.0835, 0.0951 (accuracy 0.9668 -> 0.9688, margin 6.69 -> 7.51). The 50,000-step value 0.0951 agrees with the development run (0.0951).
- C1 MiniLM-L6-H384 (22,565,376 parameters): 1.33 h training (4,799 s), 0.095 s/step. Held-out loss at 10k/20k/30k/40k/50k: 0.2275, 0.1934, 0.1928, 0.1745, 0.1676 (accuracy 0.9316 -> 0.9473, margin 5.69 -> 6.70).
- Held-out set has 531 examples (noise about 9% between neighbouring points); these are monitoring values, not results. MRR@10 not yet measured: next is an eval session for the two C1 runs.
- Log time stamps are written in batches by Kaggle (long gaps between lines are not pauses of training).

## Archive copy of 27 Dec 2026 (cumulative Kaggle output, version #2 of kaggle_runf6158e0423)
- Downloaded as "results (1).zip" (1,794,059,490 bytes), extracted to `thesis_runs_archive\extract_C1_20261227\thesis_runs\final\seed42\` (bert/C0, bert/C0_100000, distilbert/C1, minilm/C1). It is cumulative: it contains the evaluation folders of C0 and C0_100000 as well as the two new C1 runs. SHA-256 of all four `final/model.safetensors` match the values in the runs' `run_summary.json`.
- Logs and configs of all sessions so far were copied beside it (kaggle_session1_log, kaggle_eval_session_log, kaggle_session_C0x_log, kaggle_session_C1_log, run configs, manifest). The older folder `thesis_runs_archive\final` is now redundant except for those logs; delete it only after the Drive copy is verified.
- The `repo/` folder in the zip (a clone of the code at the run's commit) is not needed; it could not be deleted from here, so delete the folder `extract_C1_20261227\repo` in Explorer.

## Laptop check of C0 (27 Dec 2026, scripts/verify_checkpoint_cpu.py)
- Laptop: Windows 11 (10.0.26300), Python 3.12.10, torch 2.14.1+cpu, transformers 5.24.0, 4 threads, fp32. Kaggle: transformers 5.24.0, torch 2.11.0+cu130, fp16 on a T4. Run: `bert/C0` (SHA-256 6c47cb16...65, equal to run_summary.json).
- 50 fixed dev-small queries (seed 42), top 20 Kaggle passages each (1,000 distinct passages): max |score difference| 0.00021, mean 0.000032; top-1 agreement 1.00; top-5 overlap 1.00; Spearman within the 20 candidates, mean 0.9995, minimum 0.994.
- Reading: the checkpoint loads and computes the same function on the laptop to within fp16 rounding; the small rank changes (minimum Spearman 0.994) are consistent with near-tied scores. The check covers 50 queries and the Kaggle top-20 only; it does not test retrieval over the full collection. The thresholds in the script are provisional and were not used to tune anything. The 168 s taken is NOT a latency measurement (uncontrolled conditions).
- Output: `eval/laptop_check.json` in the C0 run folder of the archive (copy to Drive with the folder). To repeat for the two C1 models after their Kaggle evaluation.

## 28 December 2026: Kaggle evaluation of the two C1 runs (seed 42, repository 46452cf)
Session about 3.0 h (10,857 s), 2 x T4 available, one used. Log: thesis_runs_archive/session_logs/kaggle_session_C1_eval_log.txt.
Observations (full MS MARCO passage collection, 8,841,823 passages; cross-check with the independent implementation ok on dev-small):
- C1 DistilBERT: dev-small MRR@10 0.2854, nDCG@10 0.3390, Recall@100 0.8006, Recall@1000 0.9350; TREC DL 2019 MRR@10 0.7807, nDCG@10 0.6001; 2020 MRR@10 0.7762, nDCG@10 0.6005. The dev-small MRR@10 equals the development-run value (0.2854, 50,000 steps).
- C1 MiniLM-L6-H384: dev-small MRR@10 0.2568, nDCG@10 0.3074, Recall@100 0.7559, Recall@1000 0.9034; TREC DL 2019 MRR@10 0.7492, nDCG@10 0.5369; 2020 MRR@10 0.7391, nDCG@10 0.5673.
- C0 BERT-base and C0_100000 were skipped as already evaluated (cached values unchanged).
Not done: the export cell (Cell 7) was not in the Kaggle notebook for this session, so no session_export zip exists; the eval folders must be taken from the cumulative output once.
Interpretation (preliminary): the student baselines order as expected by size (BERT 0.2910 > DistilBERT 0.2854 > MiniLM 0.2568); single seed, no variability estimate yet.

## Laptop check of the two C1 runs (28 Dec 2026, scripts/verify_checkpoint_cpu.py)
Same setup as the C0 check (Windows 11, Python 3.12.10, torch 2.14.1+cpu, transformers 5.24.0, 4 threads, CPU fp32 against Kaggle fp16; 50 fixed dev-small queries x top-20 Kaggle passages = 1,000 passages). Observations:
- DistilBERT C1: max |score diff| 0.000188, mean 0.0000367, top-1 agreement 0.98 (one query of 50 differs), top-5 overlap 1.0, Spearman mean 0.99982 (min 0.99850); weights SHA-256 matches run_summary. PASS under the provisional thresholds (max diff 0.01, top-1 >= 0.9).
- MiniLM C1: max 0.000229, mean 0.0000422, top-1 1.0, top-5 overlap 1.0, Spearman mean 0.99985 (min 0.99850); SHA-256 matches. PASS.
Scope: covers only the Kaggle top-20 of 50 queries, not whole-collection retrieval. The 73.2 s and 23.9 s are not latency measurements. The thresholds remain provisional.

## 28 December 2026: Kaggle training session C2:bert:distilbert (seed 42, repository 526fcd2)
Settings: MODE train, FINAL True, BUDGET_HOURS 8.0 (budget not reached), 1 of 2 T4 used. Session 16,560 s (4.6 h): teacher margins for BERT 5,992 s (1.66 h; saved as final/seed42/bert/margins_50000.npy and reusable by C2:bert:minilm), training 2.90 h (0.2075 s/step), no resume needed. Run folder: final/seed42/bert-distilbert/C2 (66,362,880 parameters). Export zip: session_20261228T104058Z.zip, 539 MB, 17 files, SHA-256 fa916c8817042dc8843d4c90eb459b5678e13cb1901b09c2a3eac3fa08f0375e (export cell worked).
Observation: held-out monitoring values (531 triples; same evaluate_pairs function as for C1: contrastive loss, pairwise accuracy, mean margin), C2 vs C1 DistilBERT:
- step 10,000: loss 0.1354 vs 0.1202; 20,000: 0.1144 vs 0.1079; 30,000: 0.1074 vs 0.1005; 40,000: 0.1107 vs 0.0835; 50,000: 0.1217 vs 0.0951.
- accuracy at 50,000: 0.9609 vs 0.9688; mean margin 8.01 vs 7.51.
These are monitoring values only (about 9% noise at this sample size) and are not retrieval effectiveness. They give no sign of a gain from distillation; MRR@10 on dev-small decides (pending Kaggle evaluation).

## C2 evaluation: BERT -> DistilBERT, Margin-MSE (Kaggle, 28 Dec 2026, session 7,165 s, repository 526fcd2)
Full collection (8,841,823 passages), cross-check with the independent implementation ok on dev-small. Export zip session_20261228T145705Z.zip, 85 MB, 6 files, SHA-256 8cdb9780aa849cfa7da3325e79ef9f18923edb2cad66a182fafb5dc756728756.
Observations (seed 42), C2 against C1 (same student, no distillation) and the teacher C0:
- dev-small MRR@10: C2 0.2744, C1 0.2854, C0 0.2910. nDCG@10: 0.3267, 0.3390, 0.3440. Recall@100: 0.7812, 0.8006, 0.8039. Recall@1000: 0.9214, 0.9350, 0.9355.
- C2 minus C1 on dev-small MRR@10: -0.0110 (the half-width of the paired test in the development runs was about 0.005; the paired test on the per-query values has not been run yet).
- TREC DL 2019 MRR@10: C2 0.8031, C1 0.7807, C0 0.7868; nDCG@10 0.6018, 0.6001, 0.6060. TREC DL 2020 MRR@10: 0.7889, 0.7762, 0.7665; nDCG@10 0.5763, 0.6005, 0.6017. These sets have 43 and 54 queries; the differences are not interpreted and no decision uses them.
Facts about the design that matter for interpretation: C2 is trained with Margin-MSE alone (one explicit negative per query, no in-batch negatives), while C1 uses the contrastive loss with 63 in-batch negatives. So C2 against C1 differs in the training signal and in the loss structure; Chapter 3 currently says it changes only the signal.
Interpretation (preliminary, a hypothesis, not tested): the drop may come from dropping the in-batch negatives, or from a teacher (0.2910) barely better than the student baseline (0.2854), which gives little extra information. An ablation would be needed to say which.

## Paired tests on dev-small, per-query MRR@10 and nDCG@10 (28 Dec 2026; seed 42, one training run per model)
Method: stats.per_query_scores, stats.compare (paired sign-flip randomisation test with 100,000 permutations, percentile bootstrap CI with 10,000 resamples over the 6,980 queries); a one-off script, same functions as scripts/analyze_results.py. The numbers for the thesis come from analyze_results.py once all runs exist. These tests measure query-sampling variability only; variability from training (seeds) is not measured yet.
- C2 - C1 (distillation against no distillation, DistilBERT): MRR@10 -0.0111, 95% CI [-0.0158, -0.0064], p = 0.00001, dz -0.055; nDCG@10 -0.0124, CI [-0.0167, -0.0080], p = 0.00001.
- C1 - C0 (student baseline against teacher): MRR@10 -0.0056, CI [-0.0113, +0.0000], p = 0.056, dz -0.023; nDCG@10 -0.0050, CI [-0.0103, +0.0002], p = 0.063.
- C2 - C0: MRR@10 -0.0166, CI [-0.0216, -0.0116], p = 0.00001; nDCG@10 -0.0174, CI [-0.0221, -0.0127].
V2 (the teacher exceeds the directly trained student by more than its variability): not clearly met for BERT -> DistilBERT. The teacher is 0.0056 above C1 and the interval reaches zero (p = 0.056).
Observation: the distilled student is lower than its baseline, and the difference is clear against query sampling. Cause not established (loss structure or weak teacher, see the C2 entry). Single seed: whether the sign holds across training seeds is untested.

## C3 training session (29 Dec 2026; Kaggle T4, seed 42, hand-over = output of the C2 evaluation session, repository 3155683... not used; Kaggle cloned 31556835b8e5)
Tasks: C3:distilbert:L1, C3:distilbert:L2, C3:minilm:L1, C3:minilm:L2. All four finished, exit 0, 8,723 s in total (2.42 h). Each starts from the step-25,000 model of its C1 run, prunes it (L1 keeps layers [0,1,3,5], L2 keeps [0,5]) and trains 25,000 steps (50,000 in total).
Parameters / training time of the pruned phase: DistilBERT L1 52,187,136 (1.02 h), L2 38,011,392 (0.57 h); MiniLM L1 19,016,448 (0.49 h), L2 15,467,520 (0.32 h). Unpruned: DistilBERT 66,362,880; MiniLM 22,565,376.
Held-out monitoring at step 50,000 (531 triples; training-time proxy only, not a retrieval result): DistilBERT L1 loss 0.1189, acc 0.957, margin 6.89; L2 0.1840, 0.930, 5.84; MiniLM L1 0.1843, 0.949, 6.22; L2 0.2544, 0.908, 5.32. C1 DistilBERT at 50k: loss 0.0951, acc 0.969, margin 7.51.
Notes: pooler.dense weights reported MISSING when loading the MiniLM step-25,000 checkpoint; the pipeline uses mean pooling, so the pooler is not part of the embedding (to confirm in code). Export zip session_20261229T071159Z.zip, 1003 MB, 68 files, SHA-256 f406fe997f5436f353dce99048a61637ad3f5f1b118016c321ff8b37bf95475b. Archive verification and evaluation: pending.

## C3 evaluation session (29 Dec 2026; Kaggle T4, seed 42, full collection of 8,841,823 passages, dev-small 6,980 queries)
Session time 13,783 s (3.83 h), longer than the estimate of about 3 h (scaling the unpruned evaluation times by layers kept). Earlier runs came from cache. Repository 785caca. Export zip session_20261229T185819Z.zip, 340 MB, 24 files, SHA-256 d3248f9b8476d27a8b1190d52a85c9de8a1f1c1f69002a65c6d1dc67c1f0749d. Passage encoding times: DistilBERT L1 5,470 s, L2 3,138 s (C1 DistilBERT 7,374 s in its evaluation session).
dev-small MRR@10 / nDCG@10 / Recall@100 / Recall@1000 (identification of models by task order and parameter count; archive check pending):
- DistilBERT C1 (66.36 M): 0.2854 / 0.3390 / 0.8006 / 0.9350
- DistilBERT C3_L1 (52.19 M): 0.2689 / 0.3208 / 0.7826 / 0.9288
- DistilBERT C3_L2 (38.01 M): 0.2490 / 0.2983 / 0.7499 / 0.9141
- MiniLM C1 (22.57 M): 0.2568 / 0.3074 / 0.7559 / 0.9034
- MiniLM C3_L1 (19.02 M): 0.2453 / 0.2941 / 0.7352 / 0.8915
- MiniLM C3_L2 (15.47 M): 0.2224 / 0.2661 / 0.6902 / 0.8696
Differences from the own C1 (MRR@10): DistilBERT L1 -0.0165, L2 -0.0364; MiniLM L1 -0.0115, L2 -0.0344. Paired tests: pending.

## Paired tests, C3 against C1 (30 Dec 2026; dev-small, per-query MRR@10, 6,980 queries, seed 42)
Archive check: 9 of 9 models match their SHA-256, all evaluated. One-off script, same stats functions as analyze_results.py (sign-flip randomisation 100,000 permutations; percentile bootstrap 10,000). Query sampling only; training variability not measured. Raw p-values, no Holm adjustment (the final analysis applies it).
- DistilBERT C3_L1 - C1: -0.0166, CI [-0.0222, -0.0109], p = 0.00001, dz -0.067
- DistilBERT C3_L2 - C1: -0.0364, CI [-0.0435, -0.0293], p = 0.00001, dz -0.119
- DistilBERT C3_L2 - C3_L1: -0.0199, CI [-0.0263, -0.0135], p = 0.00001
- MiniLM C3_L1 - C1: -0.0115, CI [-0.0167, -0.0062], p = 0.00005, dz -0.051
- MiniLM C3_L2 - C1: -0.0344, CI [-0.0416, -0.0271], p = 0.00001, dz -0.110
- MiniLM C3_L2 - C3_L1: -0.0229, CI [-0.0294, -0.0164], p = 0.00001
- DistilBERT C3_L2 - MiniLM C1 (different students; descriptive): -0.0078, CI [-0.0148, -0.0006], p = 0.031

## 30 Dec 2026 - Demo UI rework
- demo/app.py rewritten: model labels and groups, comparison table (layers, params, size, encode/search/total ms, speed vs reference, top-1 agreement, top-k overlap), median-of-N timing after a warm-up, example chips, "Prepare models" (POST /api/load), dark mode. Backups: demo/app.py.bak_ui, tests/test_scripts.py.bak_ui.
- Tested in the sandbox: 4 of 4 tests in tests/test_scripts.py pass; run on 4 real checkpoints (MiniLM C1/C3 L1/C3 L2, DistilBERT C3 L2) and checked in a headless browser. Sandbox timings are not laptop timings.

## 30 Dec 2026 - CPU measurement pilot
- Pilot (1 round, 50 repeats, 10 s burn-in, 1 thread, laptop) covered 4 models: BERT C0 query median 75.84 ms; BERT->DistilBERT C2 36.30 ms; MiniLM C3 L1 9.13 ms; MiniLM C3 L2 5.19 ms. Pilot values only. Calibration probe drift up to 34.1 -> 43.0 ms on C0, so the laptop was not steady.
- Peak memory in the pilot (6.65 GiB BERT, ~3.4 GiB MiniLM) includes the random 1,000,000-vector search matrix, so it is not model memory. Script now also records peak_encode_bytes (high-water mark before the search test); report that for model memory and the full peak separately.
- Demo bug: Windows rejected '>' in the cache file name of "bert>distilbert"; fixed in search_index.py (1d9ed24).

## 30 Dec 2026 - CPU measurement, seed 42 (results/cpu_seed42.jsonl; 8 models x 5 rounds, 1 thread, pinned, 120 s burn-in, 1000 timed queries per round)
- The laptop switched between two CPU speed states during the run: calibration probe ~39-41 ms (slow state) vs ~25-30 ms (fast state), about 30% faster. Which models caught a fast round was random, so the pre-specified statistic (minimum over rounds of per-round median) is biased by state: e.g. DistilBERT C1 30.6 ms (fast round) vs 43.6 ms (slow), MiniLM C3 L2 3.6 vs 6.1 ms.
- Post-hoc analysis (deviation, to be recorded in decisions.md): rounds with probe >=38 ms before and >=34 ms after (slow state) only. Median query encoding ms (rounds used): BERT C0 85.7 (4); C2 DistilBERT 42.9 (5); DistilBERT C1 43.6 (2); C3 DistilBERT L1 29.1 (3), L2 15.2 (5); MiniLM C1 16.0 (5); C3 MiniLM L1 10.8 (4), L2 6.1 (3). Ratios to the teacher: 0.50 / 0.51 / 0.34 / 0.18 / 0.19 / 0.13 / 0.07. Within a state the ratios are stable (DistilBERT 6->4 layers: 1.50x slow, 1.47x fast).
- Peak process memory when encoding only (GiB): BERT 1.47, DistilBERT C1/C2 1.02, DistilBERT L1 0.88, L2 0.78, MiniLM C1 0.66, L1 0.65, L2 0.62 (includes interpreter and library baseline). The 6.4-6.6 GiB totals include the random 1M-vector search matrices.
- Brute-force exact search over random vectors, slow state, 1 thread: 768-d 26 ms at 100,000 and 260 ms at 1,000,000 vectors regardless of layers; 384-d 15 ms and 150 ms. Layer pruning does not change search cost; only the embedding dimension does.
- Passage encoding throughput (batch 32, 1 thread, slow state): BERT 2/s, C2 5/s, DistilBERT L2 15/s, MiniLM C1 17/s, MiniLM L2 49/s. Extrapolated to 8.84M MS MARCO passages: 41 days (BERT) vs 2.1 days (MiniLM L2). Extrapolation only.

## 31 Dec 2026 - CPU measurement repeated with Maximum processor state 99% (results/cpu_seed42_fixed.jsonl)
- Same command and settings as cpu_seed42.jsonl; turbo off by the 99% cap. The probe is now flat (38-41 ms; no 25-30 ms state). The clock is about 3% slower than the slow state of the first run (BERT 88.5 vs 85.7 ms).
- Remaining instability: in rounds 0-1 five models (DistilBERT C1, C2, C3 L1, C3 L2, MiniLM C1) ran about 13% faster at probe 38.2-38.5 ms. So the minimum over rounds is still slightly biased for them; BERT, MiniLM C3 L1/L2 were stable (spread <=0.7%, BERT 5.5% from one round of 93.1 ms).
- Median over rounds (primary, deviation from the pre-specified minimum), ms [min over rounds], ratio to teacher (median): BERT C0 88.5 [88.3] 1.00; C2 44.4 [38.7] 0.502; DistilBERT C1 44.5 [38.7] 0.503; C3 DistilBERT L1 30.1 [26.3] 0.340, L2 15.7 [13.7] 0.177; MiniLM C1 16.2 [14.0] 0.183; C3 MiniLM L1 11.3 [11.3] 0.128, L2 6.36 [6.35] 0.072.
- Threshold "<=50% of the teacher's latency": C2 is on the line (0.502 median, 0.438 best round); do not claim it as met. All pruned and MiniLM models meet it clearly.
- Search over random vectors (median): 768-d 26.4 ms at 100,000, 265 ms at 1,000,000; 384-d 15.4 and 153 ms. Same as the first run's slow state, independent of layers.
- Passage throughput (passages/s): BERT 2, C2 5, DistilBERT C1 5, L1 7, L2 15, MiniLM C1 17, L1 25, L2 49.
