# Search demo

A small local web page that lets you type a question and compare what the original and the
compressed retrieval models return, and what each one costs on this computer's CPU.

    python demo/app.py --runs-root "C:\Users\Mesele\thesis\thesis_runs_archive\runs\final\seed42" --docs demo/sample_docs.jsonl --threads 1

Open http://127.0.0.1:8000 (the address is printed at start-up).

What you see
- Model pills grouped by student (BERT, DistilBERT, MiniLM-L6), with layers and parameters.
  Select two or more, type a question (or click an example), press Search.
- A comparison table: layers, parameters, size on disk, query-encoding time, search time,
  total time, speed against a chosen reference model, whether the top result is the same, and
  top-k overlap with the reference ranking.
- Per-model result lists, tagged "also in reference" / "not in reference".
- Timing is the median of 1, 10 or 30 runs after one discarded warm-up.
- "Prepare models" builds all document indexes in advance (`POST /api/load`).

Options: `--docs FILE.jsonl` (fields `title`, `text`), `--example "question"` (repeatable),
`--threads N`, `--port N`.

Limits: illustration only. Agreement with the reference ranking is not relevance. The 25 sample
documents make search time negligible. The thesis results come from the controlled MS MARCO
experiments, and the latency figures come from `scripts/final_cpu_measure.py`, not this page.
