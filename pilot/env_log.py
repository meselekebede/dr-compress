"""env_log.py -- record the hardware/software environment of an experiment run.

Usage:
    python env_log.py --tag laptop              # one-off snapshot
    python env_log.py --tag laptop --sample-seconds 20   # also sample CPU load/frequency

Writes  logs/env_<tag>_<UTC timestamp>.json  and  logs/pip_<tag>_<UTC timestamp>.txt.
Every collector is wrapped so that a failure is recorded, not raised.
Status: written for the pilot; tested on Linux only (see README_pilot.md).
"""
import argparse, hashlib, json, os, platform, shutil, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

PACKAGES = ["torch", "transformers", "sentence-transformers", "faiss-cpu", "faiss-gpu",
            "numpy", "scipy", "psutil", "ir-measures", "ir-datasets", "pytrec-eval-terrier",
            "datasets", "accelerate", "onnx", "onnxruntime", "safetensors", "tokenizers"]


def _safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {type(e).__name__}: {e}"


def _run(cmd, timeout=15):
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, shell=isinstance(cmd, str))
    return (out.stdout or out.stderr).strip()


def cpu_info():
    info = {"platform_processor": platform.processor(), "machine": platform.machine()}
    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["logical_cpus"] = psutil.cpu_count(logical=True)
        f = psutil.cpu_freq()
        info["psutil_freq_mhz"] = None if f is None else {"current": f.current, "min": f.min, "max": f.max}
    except Exception as e:  # noqa: BLE001
        info["psutil_error"] = str(e)
    system = platform.system()
    if system == "Windows":
        info["wmi"] = _safe(_run, ["powershell", "-NoProfile", "-Command",
            "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,"
            "NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json -Compress"])
    elif system == "Linux":
        def model_name():
            for line in open("/proc/cpuinfo"):
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        info["model_name"] = _safe(model_name)
    elif system == "Darwin":
        info["model_name"] = _safe(_run, ["sysctl", "-n", "machdep.cpu.brand_string"])
    return info


def memory_modules():
    """Installed memory modules (capacity, speed, type), which matter for memory-bound CPU timings.
    Windows: Win32_PhysicalMemory.  Linux: dmidecode needs root, so it is only attempted there.
    The number of modules is a hint about channels, not a proof (the BIOS decides)."""
    system = platform.system()
    if system == "Windows":
        raw = _run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_PhysicalMemory | Select-Object BankLabel,DeviceLocator,Capacity,"
                    "Speed,ConfiguredClockSpeed,Manufacturer,PartNumber,SMBIOSMemoryType | ConvertTo-Json -Compress"])
        data = json.loads(raw)
        data = [data] if isinstance(data, dict) else data
        mods = [{"slot": d.get("DeviceLocator"), "bank": d.get("BankLabel"),
                 "capacity_gb": round((d.get("Capacity") or 0) / 2**30, 2),
                 "speed_mts": d.get("Speed"), "configured_mts": d.get("ConfiguredClockSpeed"),
                 "manufacturer": (d.get("Manufacturer") or "").strip(), "part": (d.get("PartNumber") or "").strip(),
                 "smbios_type": d.get("SMBIOSMemoryType")} for d in data]
        return {"n_modules": len(mods), "installed_gb": round(sum(m["capacity_gb"] for m in mods), 2), "modules": mods}
    if system == "Linux" and shutil.which("dmidecode") and os.geteuid() == 0:
        return {"dmidecode": _run(["dmidecode", "-t", "memory"], timeout=30)[:4000]}
    return {"note": "module details not collected on this platform"}


def memory_info():
    import psutil
    vm = psutil.virtual_memory()
    return {"total_gb": round(vm.total / 2**30, 2), "available_gb": round(vm.available / 2**30, 2),
            "modules": _safe(memory_modules)}


def disk_info(path="."):
    u = shutil.disk_usage(path)
    return {"path": str(Path(path).resolve()), "total_gb": round(u.total / 2**30, 1), "free_gb": round(u.free / 2**30, 1)}


def power_info():
    import psutil
    info = {}
    try:
        b = psutil.sensors_battery()
        info["battery"] = None if b is None else {"percent": b.percent, "plugged_in": b.power_plugged}
    except Exception as e:  # noqa: BLE001   (e.g. Colab has no /sys/class/power_supply)
        info["battery"] = f"unavailable: {type(e).__name__}"
    if platform.system() == "Windows":
        info["windows_power_scheme"] = _safe(_run, "powercfg /getactivescheme")      # base plan only; stays 'Balanced' on Windows 11
        # The Windows 11 'Power mode' slider is an overlay on the plan and is NOT shown by the line above. It is stored in the
        # registry as a GUID; the labels below are the commonly documented ones and are UNVERIFIED by the author, so the raw GUID is
        # always kept.  An empty value usually means the default overlay (Balanced).
        raw = {}
        for name in ("ActiveOverlayAcPowerScheme", "ActiveOverlayDcPowerScheme"):
            raw[name] = _safe(_run, ["powershell", "-NoProfile", "-Command",
                "(Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Power\\User\\PowerSchemes' "
                f"-ErrorAction SilentlyContinue).{name}"])
        labels = {"ded574b5-45a0-4f42-8737-46345c09c238": "Best performance (believed)",
                  "961cc777-2547-4f9d-8174-7d86181b8a7a": "Best power efficiency (believed)",
                  "00000000-0000-0000-0000-000000000000": "Balanced (believed)"}
        info["windows_power_mode_overlay"] = {k: {"raw": v, "label": labels.get(str(v).strip().lower(), "unknown or default")}
                                              for k, v in raw.items()}
    return info


def package_versions():
    from importlib import metadata
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def torch_info():
    import torch
    info = {"version": torch.__version__, "num_threads": torch.get_num_threads(),
            "num_interop_threads": torch.get_num_interop_threads(),
            "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
            "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update({"cuda_version": torch.version.cuda, "gpu_name": p.name,
                     "gpu_memory_gb": round(p.total_memory / 2**30, 2)})
    return info


def nvidia_smi():
    if shutil.which("nvidia-smi") is None:
        return None
    return _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])


def git_commit(path="."):
    """Commit hash, with '+uncommitted' appended if the working tree has changes (so the hash is not over-trusted)."""
    try:
        r = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=15)
        if r.returncode != 0:
            return None
        h = r.stdout.strip()
        st = subprocess.run(["git", "-C", path, "status", "--porcelain"], capture_output=True, text=True, timeout=15)
        return h + ("+uncommitted" if st.stdout.strip() else "")
    except Exception:  # noqa: BLE001
        return None


def pip_freeze():
    from importlib import metadata
    return sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions() if d.metadata["Name"])


def cpu_sample(seconds=20, interval=1.0):
    """Sample system CPU load and psutil frequency. Frequency reporting on Windows is often static,
    so treat it as indicative only; use latency drift across repeats as the real throttling check."""
    import psutil
    loads, freqs = [], []
    t_end = time.time() + seconds
    while time.time() < t_end:
        loads.append(psutil.cpu_percent(interval=interval))
        f = psutil.cpu_freq()
        if f:
            freqs.append(f.current)
    summ = lambda xs: None if not xs else {"min": min(xs), "mean": sum(xs) / len(xs), "max": max(xs)}  # noqa: E731
    return {"seconds": seconds, "cpu_percent": summ(loads), "freq_mhz": summ(freqs)}


def collect(tag="run", sample_seconds=0, out_dir="logs", workdir="."):
    env = {
        "tag": tag,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python": sys.version,
        "cpu": _safe(cpu_info),
        "memory": _safe(memory_info),
        "disk": _safe(disk_info, workdir),
        "power": _safe(power_info),
        "packages": _safe(package_versions),
        "torch": _safe(torch_info),
        "nvidia_smi": _safe(nvidia_smi),
        "env_vars": {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES"]},
        "git_commit": git_commit(workdir),
    }
    if sample_seconds:
        env["cpu_sample"] = _safe(cpu_sample, sample_seconds)
    freeze = _safe(pip_freeze)
    if isinstance(freeze, list):
        env["pip_freeze_sha256"] = hashlib.sha256("\n".join(freeze).encode()).hexdigest()
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jpath = Path(out_dir) / f"env_{tag}_{stamp}.json"
    jpath.write_text(json.dumps(env, indent=2, default=str))
    if isinstance(freeze, list):
        (Path(out_dir) / f"pip_{tag}_{stamp}.txt").write_text("\n".join(freeze))
    return env, str(jpath)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out-dir", default="logs")
    ap.add_argument("--sample-seconds", type=int, default=0)
    a = ap.parse_args()
    env, path = collect(a.tag, a.sample_seconds, a.out_dir)
    print(json.dumps(env, indent=2, default=str))
    print(f"\nSaved: {path}")
