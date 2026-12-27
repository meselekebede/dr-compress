# Environment (updated 1 Dec 2026)

Two environments are used, and results from one are never used as the other's measurements.

| | Training / evaluation of effectiveness | CPU measurement (all latency, memory and size claims) |
|---|---|---|
| Machine | Google Colab, Tesla T4 (15 GB), 2 vCPU, 12.7 GB RAM | Windows 11 (10.0.26300) laptop, i7-10610U (4 cores / 8 threads, base 1.80 GHz), RAM upgraded from 15.78 GB (usable) to 32 GB (stated by the student, 1 Dec 2026; module sizes, speed and channels still to be recorded by `check_env.py`), 505 GB free disk (recorded 24 Nov 2026) |
| Python | 3.13.16 (recorded 11 Nov 2026) | 3.12.10 (recorded 24 Nov 2026) |
| torch | 2.14.1+cu130 | 2.14.1+cpu (installed 24 Nov 2026) |
| transformers / tokenizers / safetensors | 5.22.1 / 0.23.3 / 0.8.0 | same versions, pinned in `requirements.txt` |
| Reference record | `docs/reference/env_colab_cost_20261111.json` | `logs/env_laptop_20261124T132925Z.json` |

## Where files are
- Code and docs: `C:\Users\Mesele\thesis\04_project` (Git; one commit so far).
- Data master copy (read-only): `H:\My Drive\Thesis\thesis_data\msmarco_passage\` (collection.tsv 3,047,540,622 bytes, dev-small queries and qrels; MANIFEST.json with SHA-256). Training queries, qrels and top-1000 lists are NOT downloaded yet.
- Colab run outputs: `H:\My Drive\Thesis\thesis_runs\<run_id>\`. Only `pilot_cost_20261111` exists so far.
- The Drive letter was G: until 24 Nov 2026; it is H: now. Code reads it from `configs/paths.yaml` (`drive_root`) or the environment variable `DR_DRIVE_ROOT`.

## Set-up and checks
1. Laptop: `powershell -ExecutionPolicy Bypass -File scripts\setup_laptop.ps1` (creates `.venv`, installs pinned packages, runs the tests and `scripts/check_env.py`). Status: run on the laptop on 24 Nov 2026 (0 FAIL, 1 WARN: low free RAM).
2. Colab: use `notebooks/setup_and_cost_colab.ipynb` and run `scripts/check_env.py --role colab`.
3. Before every timing run: plugged in, Power mode "Best performance", other programs closed, at least 8 GB free RAM, CUDA hidden (`CUDA_VISIBLE_DEVICES=""`), thread count set explicitly (1 and 4), warm-up and repeats recorded. `check_env.py` warns on the items it can detect (battery, RAM, CUDA); it does not warn about the Windows power mode. `env_log.py` records the Windows 11 Power-mode overlay (raw registry GUID plus a label that is unverified); `powercfg /getactivescheme` alone always says 'Balanced' and does not show the slider, so the setting should also be noted by hand.

## Memory budget (decision of 1 Dec 2026, provisional, advisor to confirm)
- The laptop now has 32 GB, but the thesis keeps a **deployment budget of 16 GB**. The hardware no longer enforces it, so it is enforced by measurement: each configuration runs in its own process, `dr_compress.benchmark.peak_process_memory_bytes()` (Windows peak working set) is recorded, and the configuration meets the budget only if the peak is below 16 GiB with the model and the evaluation index loaded.
- All laptop timings taken before the upgrade (pilot: BERT-base 48.9 ms per query, etc.) must be re-measured; memory speed and channel configuration can change memory-bound timings. Pilot numbers stay in the log as pilot results.
- A full flat index of the collection (about 27 GB) now would fit in installed RAM but not in the budget, so it is still not used for CPU measurements.
- Before the final runs: `python scripts/check_env.py --role laptop --smoke` with other programs closed and the power mode on Best performance. It reports the memory modules (a single module means single-channel memory).

## Known limits
- Colab results give effectiveness and training cost only. Colab hardware varies between sessions (encoding throughput differed by 10-20% between two runs on the same GPU type).
- The measured laptop is one machine and does not represent all resource-constrained environments.
- Energy is not measured.


## Kaggle training environment and the laptop check (27 Dec 2026)
- Real runs (C0, C1) were trained and evaluated on Kaggle: Python 3.13.16, torch 2.11.0+cu130, **transformers 5.24.0** (pinned in Cell 1 of `notebooks/kaggle_run.ipynb`), Tesla T4 (one of two used), fp16 autocast for evaluation. The table above (Colab, transformers 5.22.1, torch 2.14.1) describes the earlier pilot environment only; the pin in `requirements.txt` is now transformers 5.24.0 (decision 25 Dec 2026). torch differs between the training platform (2.11.0) and the laptop (2.14.1+cpu); this is why the check below is needed. tokenizers and safetensors versions of the Kaggle session were not printed; record them in the next session log.
- Laptop RAM is 32 GB (upgrade, 1 Dec 2026); the 16 GB deployment budget is enforced by measurement (see above).
- **Check before any CPU measurement:** `python scripts/verify_checkpoint_cpu.py --run <runs>/seed42/<model>/<config> --data-root "H:/My Drive/Thesis/thesis_data/msmarco_passage/raw"`. It re-encodes 50 fixed dev-small queries and their top-20 Kaggle passages on the CPU in fp32 and compares scores and ranking with the Kaggle retrieval in `<run>/eval/dev-small_top1000.npz` (fp16 on the GPU). Output: `<run>/eval/laptop_check.json` (scores, thresholds (provisional), library versions, SHA-256 of the weights). It needs the Kaggle evaluation of that run first, so C0 can be checked now and C1 after its evaluation session.
