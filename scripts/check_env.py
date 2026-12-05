"""check_env.py -- verify that this machine is ready for the thesis experiments (implementation Stage 1).

Run from the repository root with the project virtual environment active:
    python scripts/check_env.py --role laptop --data-dir "H:/My Drive/Thesis/thesis_data/msmarco_passage/raw"
Options:  --smoke  also load a small model (needs internet once) and time one query encode.

It prints PASS / WARN / FAIL per check, writes the full environment record with pilot/env_log.py, and
exits with 1 if any check FAILs.  WARN means the run is allowed but the cause must be recorded.
Status: written 24 Nov 2026; tested on Linux only (see docs/environment.md).
"""
import argparse, json, platform, shutil, sys, time
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pilot"))
REFERENCE = REPO / "docs" / "reference" / "env_colab_cost_20261111.json"


def _ver(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def _mm(v):
    """major.minor of a version string, or None."""
    try:
        return ".".join(v.split("+")[0].split(".")[:2])
    except Exception:  # noqa: BLE001
        return None


def check_python():
    v = sys.version_info
    ok = (v.major, v.minor) >= (3, 10)
    return ("PASS" if ok else "FAIL", f"Python {platform.python_version()} (needs >= 3.10)")


def check_packages(reference):
    out = []
    ref_pk = (reference or {}).get("packages", {})
    for pkg in ["torch", "transformers", "numpy", "psutil", "safetensors", "tokenizers", "pyyaml",
                "ir-measures", "ir-datasets", "pytrec-eval-terrier", "faiss-cpu"]:
        v = _ver(pkg) or _ver(pkg.replace("-", "_"))
        if v is None:
            out.append(("FAIL", f"{pkg} is not installed"))
            continue
        ref = ref_pk.get(pkg)
        if pkg in ("transformers", "tokenizers", "safetensors") and ref and _mm(ref) != _mm(v):
            out.append(("WARN", f"{pkg} {v} differs from the Colab training record {ref}; models trained on Colab "
                                f"must be re-loaded and re-checked on this machine"))
        else:
            out.append(("PASS", f"{pkg} {v}" + (f" (Colab: {ref})" if ref else "")))
    return out


def check_torch(role):
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return [("FAIL", f"torch cannot be imported: {e}")]
    res = [("PASS", f"torch {torch.__version__}, threads {torch.get_num_threads()}, "
                    f"mkldnn {torch.backends.mkldnn.is_available()}")]
    if role == "laptop":
        if torch.cuda.is_available():
            res.append(("WARN", "a CUDA device is visible: set CUDA_VISIBLE_DEVICES='' so that all timings are CPU-only"))
        else:
            res.append(("PASS", "no CUDA device visible (CPU-only measurement)"))
    return res


BUDGET_GB = 16.0   # deployment memory budget of the thesis; enforced by measuring peak process memory


def check_resources(workdir, min_avail_gb=8.0, min_free_gb=20.0):
    import psutil
    res = []
    vm = psutil.virtual_memory()
    tot, av = vm.total / 2**30, vm.available / 2**30
    res.append(("PASS" if av >= min_avail_gb else "WARN",
                f"RAM total {tot:.1f} GB, available {av:.1f} GB (checklist: >= {min_avail_gb:.0f} GB free; close other programs)"))
    if tot > BUDGET_GB * 1.2:
        res.append(("PASS", f"installed RAM ({tot:.1f} GB) exceeds the {BUDGET_GB:.0f} GB deployment budget: the budget is NOT "
                            f"enforced by the hardware, so every run must report peak process memory and compare it with {BUDGET_GB:.0f} GB"))
    try:
        from env_log import memory_modules
        mm = memory_modules()
        if "modules" in mm:
            desc = ", ".join(f"{m['capacity_gb']:.0f} GB @ {m['configured_mts'] or m['speed_mts']} MT/s" for m in mm["modules"])
            note = "" if mm["n_modules"] >= 2 else " (one module: single-channel, expect slower memory-bound timings)"
            res.append(("PASS" if mm["n_modules"] >= 2 else "WARN", f"memory modules: {mm['n_modules']} ({desc}){note}"))
    except Exception as e:  # noqa: BLE001
        res.append(("WARN", f"memory modules not read: {type(e).__name__}: {e}"))
    free = shutil.disk_usage(workdir).free / 2**30
    res.append(("PASS" if free >= min_free_gb else "WARN", f"disk free {free:.1f} GB at {workdir} (>= {min_free_gb:.0f} GB wanted)"))
    cores_p, cores_l = psutil.cpu_count(logical=False), psutil.cpu_count(logical=True)
    res.append(("PASS", f"CPU {cores_p} physical / {cores_l} logical cores"))
    try:
        b = psutil.sensors_battery()
        if b is not None and not b.power_plugged:
            res.append(("WARN", f"running on battery ({b.percent}%): plug in and set the power mode to Best performance"))
        elif b is not None:
            res.append(("PASS", "plugged in"))
    except Exception:  # noqa: BLE001
        pass
    return res


def check_data(data_dir):
    if not data_dir:
        return [("WARN", "no --data-dir given; data files not checked")]
    d = Path(data_dir)
    res = []
    for name, expect in [("queries.dev.small.tsv", 6980), ("qrels.dev.small.tsv", 7437)]:
        p = d / name
        if not p.exists():
            res.append(("FAIL", f"{p} is missing"))
            continue
        n = sum(1 for _ in p.open(encoding="utf-8"))
        res.append(("PASS" if n == expect else "FAIL", f"{name}: {n} lines (expected {expect})"))
    p = d / "collection.tsv"
    expected_bytes = 3047540622  # MANIFEST.json, 11 Nov 2026
    if p.exists():
        size = p.stat().st_size
        res.append(("PASS" if size == expected_bytes else "FAIL",
                    f"collection.tsv {size} bytes ({size / 2**30:.2f} GiB; manifest {expected_bytes})"))
    else:
        res.append(("WARN", "collection.tsv not found here (not needed on the laptop except for the sub-collection build)"))
    return res


def smoke(model="nreimers/MiniLM-L6-H384-uncased", threads=4):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    tok, m = AutoTokenizer.from_pretrained(model), AutoModel.from_pretrained(model).eval()
    load = time.perf_counter() - t0
    x = tok("what is the capital of ethiopia", return_tensors="pt", truncation=True, max_length=32)
    with torch.inference_mode():
        for _ in range(3):
            m(**x)
        t0 = time.perf_counter()
        for _ in range(20):
            m(**x)
    ms = (time.perf_counter() - t0) / 20 * 1000
    return [("PASS", f"{model}: load {load:.1f} s, query encode {ms:.1f} ms at {threads} threads (indicative only)")]


def run(role, data_dir, do_smoke, out_dir, tag):
    reference = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else None
    results = [("python", check_python())]
    results += [("packages", r) for r in check_packages(reference)]
    results += [("torch", r) for r in check_torch(role)]
    results += [("resources", r) for r in check_resources(str(REPO))]
    results += [("data", r) for r in check_data(data_dir)]
    if do_smoke:
        try:
            results += [("smoke", r) for r in smoke()]
        except Exception as e:  # noqa: BLE001
            results.append(("smoke", ("FAIL", f"{type(e).__name__}: {e}")))
    for area, (status, msg) in results:
        print(f"[{status}] {area}: {msg}")
    try:
        from env_log import collect
        _, path = collect(tag, 0, out_dir, str(REPO))
        print(f"\nEnvironment record: {path}")
    except Exception as e:  # noqa: BLE001
        print(f"\nenv_log failed: {e}")
    fails = sum(1 for _, (s, _) in results if s == "FAIL")
    warns = sum(1 for _, (s, _) in results if s == "WARN")
    print(f"\n{fails} FAIL, {warns} WARN")
    return results, fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["laptop", "colab"], default="laptop")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", default=str(REPO / "logs"))
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    _, fails = run(a.role, a.data_dir, a.smoke, a.out_dir, a.tag or a.role)
    sys.exit(1 if fails else 0)
