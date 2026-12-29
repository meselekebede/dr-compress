# Compressing dense retrieval models for CPU search

**Ongoing MSc research · Data Science · Addis Ababa University**

How much retrieval quality do we give up when we make a search model smaller? This project compares knowledge distillation and structured pruning under a 16 GB memory budget. It measures ranking quality alongside CPU latency and peak memory so a smaller checkpoint can be judged by how it actually runs.

[Experiment design](configs/experiment.yaml) · [Search demo](demo/app.py) · [Reproducibility](docs/reproducibility.md) · [Tests](tests/)

## Compare models locally

![CPU search interface with an example question about faster retrieval](docs/images/demo.png)

*Interface preview before model discovery. No trained checkpoints, rankings or benchmark results are shown.*

The demo embeds the collection once per model and caches the index. Each subsequent query runs against the selected models, with encoding and search time reported separately. The first search can include index construction, so use the benchmark scripts for controlled comparisons.

## Experiment architecture

```mermaid
flowchart TD
    A["MS MARCO training triples"] --> B["Teacher baseline · C0"]
    A --> C["Student baseline · C1"]
    B --> D["Distillation · C2"]
    C --> E["Prune and recover · C3"]
    D --> F["Distil then prune · C4"]
    C --> G["Prune then distil · C5"]
    B --> G
    B & C & D & E & F & G --> H["Evaluate each encoder"]
    H --> I["Retrieval quality · MRR@10"]
    H --> J["CPU latency and peak memory"]
```

The arrows show the training strategies, not a requirement to reuse a particular run. [Distillation](src/dr_compress/losses.py) transfers ranking information from a teacher. [Structured pruning](src/dr_compress/prune.py) physically removes layers, attention heads or feed-forward neurons. Comparing C4 with C5 asks whether the order matters.

## Set up and test

From the repository root with Python 3.10 or newer, create and activate a virtual environment. The CPU setup below is for Windows PowerShell.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest
```

**To run the demo**, replace `./runs/seed42` with a directory containing completed runs. The [sample documents](demo/sample_docs.jsonl) are included. Model weights must be supplied separately.

```sh
python demo/app.py --runs-root ./runs/seed42 --docs demo/sample_docs.jsonl --threads 1
```

Open [localhost:8000](http://127.0.0.1:8000). To specify checkpoints directly, use repeated `--model NAME=PATH` arguments pointing to each run’s `final/` directory in place of `--runs-root`.

## Reproducing an experiment

1. Review [data access and terms](docs/data.md) and the [environment notes](docs/environment.md).
2. Check the condition, seed and step budget in the [configuration](configs/experiment.yaml) before using the [experiment runner](scripts/run_experiment.py).
3. Keep [ranking evaluation](scripts/evaluate_run.py) separate from [CPU measurement](scripts/final_cpu_measure.py). GPU training time cannot establish laptop inference speed.
4. Record the configuration, seed, environment and commit alongside metrics outside the repository in `../06_results/`. Reserve final results for tagged `final-YYYYMMDD` runs.

**Thesis in progress** — *Optimizing Dense Retrieval Models through Knowledge Distillation and Pruning for Resource-Constrained Environments*. The code supports ongoing experiments. This page makes no final performance or publication claim.

[Apache 2.0](LICENSE) covers the code. Datasets retain their own terms, including the non-commercial research restriction for MS MARCO.
