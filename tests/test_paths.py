from dr_compress.paths import load_paths

def test_paths_resolve():
    p = load_paths()
    assert {"data_raw", "results_final"} <= set(p)
    assert p["data_raw"].name == "raw"
