from dr_compress.paths import load_paths

def test_paths_resolve():
    p = load_paths()
    assert {"data_raw", "results_final"} <= set(p)
    assert p["data_raw"].name == "raw"

def test_drive_paths(monkeypatch):
    monkeypatch.setenv("DR_DRIVE_ROOT", "X:/Drive/Thesis")
    p = load_paths()
    assert p["drive_runs"].name == "thesis_runs"
    assert p["drive_data"].name == "msmarco_passage"
    assert "X:" in str(p["drive_runs"]) or "Drive" in str(p["drive_runs"])
