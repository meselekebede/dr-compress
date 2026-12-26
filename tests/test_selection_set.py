import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_selection_set", REPO / "scripts" / "make_selection_set.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_selection_set_is_disjoint_from_dev_small_and_keeps_all_relevant_passages(tmp_path):
    n_col = 200
    (tmp_path / "collection.tsv").write_text("".join(f"{i}\tpassage {i}\n" for i in range(n_col)))
    qs = {str(100 + i): f"query {i}" for i in range(40)}
    (tmp_path / "dev.tsv").write_text("".join(f"{q}\t{t}\n" for q, t in qs.items()))
    (tmp_path / "qrels.tsv").write_text("".join(f"{q} 0 {(7 * int(q)) % n_col} 1\n" for q in qs))     # one relevant passage per query
    small = list(qs)[:10]
    (tmp_path / "small.tsv").write_text("".join(f"{q}\t{qs[q]}\n" for q in small))
    man = mod.build(tmp_path / "dev.tsv", tmp_path / "qrels.tsv", tmp_path / "small.tsv", tmp_path / "collection.tsv", tmp_path / "out",
                    n_queries=15, collection_size=60, seed=1)
    out = tmp_path / "out"
    chosen = [l.split("\t")[0] for l in (out / "queries.dev-select.tsv").read_text().splitlines()]
    assert len(chosen) == 15 and not set(chosen) & set(small)
    col = [l.split("\t") for l in (out / "collection.tsv").read_text().splitlines()]
    assert [int(i) for i, _ in col] == list(range(60))                                # ids renumbered, id == line number
    text = {int(i): t for i, t in col}
    for line in (out / "qrels.dev-select.tsv").read_text().splitlines():
        q, _, p, _ = line.split()
        assert text[int(p)] == f"passage {(7 * int(q)) % n_col}"                       # the relevant passage is in the sub-collection
    again = mod.build(tmp_path / "dev.tsv", tmp_path / "qrels.tsv", tmp_path / "small.tsv", tmp_path / "collection.tsv", tmp_path / "out2",
                      n_queries=15, collection_size=60, seed=1)
    assert again["sha256"] == man["sha256"]                                            # reproducible
    assert json.loads((out / "selection_manifest.json").read_text())["relevant_passages"] == 15
