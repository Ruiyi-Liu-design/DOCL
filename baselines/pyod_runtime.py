"""Run the archived PyOD stack in its own Python process."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "vendor" / "PyOD" / "requirements.txt"


def resolve_python(value=None):
    value = value or os.environ.get("DOCL_PYOD_PYTHON")
    if not value:
        executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        value = ROOT / ".venv-pyod" / executable
    resolved = shutil.which(str(value))
    if not resolved:
        raise FileNotFoundError(
            f"PyOD interpreter not found: {value}. Create a Python 3.12 virtual environment "
            f"with {REQUIREMENTS.relative_to(ROOT)} and pass --pyod-python."
        )
    # Keep the venv entry point on systems where bin/python is a symlink.
    return Path(os.path.abspath(resolved))


def invoke(python, *args, work=None):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(CUDA_VISIBLE_DEVICES="-1", TF_USE_LEGACY_KERAS="1", TF_CPP_MIN_LOG_LEVEL="2")
    if work is not None:
        env.update(
            KERAS_HOME=str(work / "keras"),
            NUMBA_CACHE_DIR=str(work / "numba"),
            TMP=str(work),
            TEMP=str(work),
            TMPDIR=str(work),
        )
    proc = subprocess.run(
        [str(resolve_python(python)), "-B", "-s", "-m", "vendor.PyOD.worker", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if work is not None:
        (work/'stdout.log').write_text(proc.stdout, encoding='utf-8')
        (work/'stderr.log').write_text(proc.stderr, encoding='utf-8')
    if proc.returncode != 0:
        raise RuntimeError(f"PyOD worker exited with code {proc.returncode}:\n{proc.stderr.strip()}")
    return proc.stdout


def runtime_info(python=None):
    return json.loads(invoke(python, "--inspect"))


def run_isolated(method, train_data, test_data, seed, banks, *, python, workspace):
    import torch

    from contextlib import nullcontext
    work = (workspace/'pyod_runtime').absolute()
    work.mkdir()
    with nullcontext():
        np.savez(work / "inputs.npz", train=train_data, test=test_data)
        (work / "config.json").write_text(
            json.dumps({"method": method, "seed": seed, "banks": banks}, allow_nan=False),
            encoding="utf-8",
        )
        invoke(python, str(work), work=work)
        with np.load(work / "scores.npz", allow_pickle=False) as arrays:
            scores = {name: arrays[name] for name in banks}
        with np.load(work / "checkpoint.npz", allow_pickle=False) as arrays:
            tensors = {name: torch.from_numpy(arrays[name]) for name in arrays.files}
        record = json.loads((work / "result.json").read_text(encoding="utf-8"))

    checkpoint = {
        "method": method,
        "parameters": record["parameters"],
        "training": record["training"],
        "state": tensors,
    }
    return checkpoint, scores, record["timing"]
