# Data notes
Record exact dataset versions, splits, download dates and licence terms here (MS MARCO passage ranking via ir_datasets). Not yet verified.

## 2026-11-11: dataset storage
- Master copy (read-only): Google Drive `MyDrive/thesis_data/msmarco_passage/` (collection, queries, qrels, training triples/hard negatives as downloaded). Derived files go in `processed/`, never over the raw files.
- At the start of each Colab session, copy the needed files to Colab local disk and read from there (Drive reads are slow).
- `MANIFEST`: source URL, download date, file sizes, SHA-256 per file; committed to the repo with the download script.
- Laptop `04_project/data/`: only dev queries (6,980), the fixed passage sample for throughput, and the fixed sub-collection for end-to-end search. The full collection is not stored on the laptop.
- Data files are not committed to Git (size, licence). Licence terms still to verify before use; do not share the Drive folder publicly.

## 2026-11-13: licence and counts verified from the official documentation
- Passage collection: 8,841,823 records (collection.tar.gz, 2.9 GB) per https://microsoft.github.io/msmarco/Datasets (accessed 13 Nov 2026).
- Terms (https://microsoft.github.io/msmarco/Notice): intended for non-commercial research purposes only; provided as is; no licence extended; rights end automatically on violation. Do not redistribute data; publish checksums and the download script only.
- Export on Drive: dev-small 6,980 queries, 7,437 qrels rows; see MANIFEST.json for SHA-256 values.
