"""Generates diagnose_missing_candidates_colab.ipynb (CPU runtime). Embeds the two scripts so the notebook runs the tested code."""
import nbformat as nbf
from pathlib import Path

sc = Path(__file__).resolve().parents[1] / "scripts"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# Why do 1,793 training queries have no hard negative? (Colab, CPU runtime)

Streams the top-1000 file once more (about 30 minutes, prints progress) and separates two causes: the query is **absent** from the file, or its list contains **only its own positives**.
Also describes the file (lines per query). Writes `DIAGNOSIS_missing_candidates.json` next to the triples. Unit-tested on a synthetic fixture only; not yet run on the real file."""),
    code("%%writefile make_train_triples.py\n" + (sc / "make_train_triples.py").read_text()),
    code("%%writefile diagnose_missing_candidates.py\n" + (sc / "diagnose_missing_candidates.py").read_text()),
    code("""from google.colab import drive
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/Thesis/thesis_data/train_triples'
!python diagnose_missing_candidates.py --triples-dir {OUT} --seed 42"""),
]
nb = nbf.v4.new_notebook(cells=cells); nb.metadata["accelerator"] = "None"
nbf.write(nb, Path(__file__).with_name("diagnose_missing_candidates_colab.ipynb")); print("written")
