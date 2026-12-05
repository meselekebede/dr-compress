# Artifact demo (planned)
A small local program that loads one compressed encoder on CPU, embeds a document collection, and answers queries with latency and memory shown. Built only after the final models exist; scope follows the Design Science "demonstration" step (Ch3).

## Search demo (added 5 Dec 2026)

`python demo/app.py --runs-root <runs>/seed42 --docs demo/sample_docs.jsonl --threads 1` opens a local page (http://127.0.0.1:8000)
that runs the same query through several of the study's models on the CPU and shows results, query/search time and model size side by side.
Illustration of the deployment scenario only; no result of the thesis comes from it.
