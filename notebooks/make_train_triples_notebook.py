"""Generates train_triples_colab.ipynb: runs scripts/make_train_triples.py on Colab (CPU runtime is enough).
The script is embedded from ../scripts so the notebook runs the code that was tested. Run: python make_train_triples_notebook.py"""
import nbformat as nbf
from pathlib import Path

scripts = Path(__file__).resolve().parents[1] / "scripts"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# Training triples for MS MARCO passage (Colab, CPU runtime is enough)

Streams `top1000.train.tar.gz` (about 11.5 GB, size from the ir_datasets 0.6.3 registry) once, **without storing it**, and writes the fixed training triples
(qid, positive pid, hard-negative pid), a held-out validation set of training queries, `queries.train.tsv`, and a manifest with SHA-256 checksums
to `MyDrive/Thesis/thesis_data/train_triples/`. The MD5 of every download is checked against the registry.

**Status:** the sampling logic is unit-tested on a synthetic fixture only. NOT yet run on the real files: the download, the MD5 check, the run time and the
run time. The first Colab run showed that the top-1000 file is NOT grouped by query (qid 825543 reappears), so the sampler was rewritten to work in any line order. Run time is unknown (a synthetic speed test of the loop alone suggests about 10 to 15 minutes, plus download and decompression); the real run is the measurement.
Run the dry-run cell first. Provisional values (Chapter 3): N x batch = 3.2 million triples, 500 validation queries, seed 42."""),
    code("%%writefile make_train_triples.py\n" + (scripts / "make_train_triples.py").read_text()),
    md("## 0. Dry run (downloads nothing)"),
    code("!python make_train_triples.py --dry-run"),
    md("## 1. Mount Drive and run (re-running with the same seed reproduces the same files)"),
    code("""from google.colab import drive
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/Thesis/thesis_data/train_triples'
!python make_train_triples.py --out-dir {OUT} --seed 42 --n-triples 3200000 --n-valid-queries 500"""),
    md("## 2. Inspect the manifest (check md5_ok is true everywhere and the shortfall is zero)"),
    code("""import json
m = json.load(open(f'{OUT}/MANIFEST_train_triples.json'))
print(json.dumps({k: m[k] for k in ['n_requested','n_train_written','n_valid_written','qrels_records','qrels_queries','top1000_queries_seen','queries_not_in_top1000','queries_without_candidates','seconds']}, indent=2))
print({k: v['md5_ok'] for k, v in m['downloads'].items()})
!head -3 {OUT}/train_triples_seed42.tsv"""),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["accelerator"] = "None"
nbf.write(nb, Path(__file__).with_name("train_triples_colab.ipynb"))
print("written")
