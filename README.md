# dr-compress: code for the thesis experiments

Companion repository for the MSc thesis *Optimizing Dense Retrieval Models through Knowledge Distillation and Pruning for Resource-Constrained Environments* (Addis Ababa University). It holds the training, compression, evaluation, CPU-benchmark and demo code. Thesis text, data and results are kept outside the repository.

**Status (5 Dec 2026):** the data, model, loss, training, pruning, retrieval and CPU-benchmark modules exist in `src/dr_compress/` with tests in `tests/`; the experiment design is in `configs/experiment.yaml` (provisional values are listed by the config loader and block a final run). The evaluation protocol was validated against a published result and the CPU sweeps have been run. No final training run has been made yet.

## Layout
```
src/dr_compress/   package: data, models, distillation, pruning, evaluation, benchmarking (to be written)
configs/           YAML run configs and paths (one config per experiment, committed)
experiments/       experiment definitions E1-E5 and run scripts; outputs go to ../06_results, not here
tests/             pytest tests (metrics vs ir_measures, shapes, pruning sanity, determinism)
scripts/           data download, index building, result aggregation
notebooks/         Colab notebooks (training on GPU); pilot_colab.ipynb is the pilot
demo/              artifact demo: local CPU search over a document collection (planned)
docs/              environment notes, data and licence notes, experiment log, reproducibility checklist
pilot/             pilot kit of 14 Oct 2026 (env logging, CPU latency bench, IR metrics, Colab helpers)
```

## Environments
- **CPU measurement** (final latency/memory numbers): Windows 11 laptop, i7-10610U, 4 cores/8 threads, 32 GB installed (16 GB until the upgrade of Nov/Dec 2026). The deployment budget is still 16 GB and is checked by peak process memory. Hardware details are recorded per run by `pilot/env_log.py`.
- **Training** (distillation, recovery fine-tuning): Google Colab GPU. Colab results are never used for latency claims.

## Setup (laptop, Windows)
```
py -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest
```

## Reproducibility rules
Every run stores its config, seed, library versions, environment log and git commit hash next to its metrics (in `../06_results/`). Final results come only from a tagged commit (`final-YYYYMMDD`). See `docs/reproducibility.md`.

## Licence
Apache License 2.0 (see `LICENSE`), as stated in Chapter 3 of the thesis. Data are not part of the repository and keep their own terms (MS MARCO is for non-commercial research use).
