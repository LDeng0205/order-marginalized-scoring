"""Paths, seeding and determinism, and result I/O shared by every experiment."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Deterministic cuBLAS needs this before CUDA is initialised, i.e. before any GPU tensor exists.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
# OMS_RESULTS_DIR redirects every output (reproduce.sh writes to reproduced/ and compares with results/).
RESULTS_DIR = Path(os.environ.get("OMS_RESULTS_DIR") or REPO_ROOT / "results").resolve()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def setup(seed: int, deterministic: bool = True) -> None:
    """Seed python, numpy and torch (all devices), force deterministic kernels, configure logging.

    Call once at the top of every entry point. With `deterministic=True`, a rerun on the same
    hardware and software stack reproduces every result bit for bit.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S",
                        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _repo_relative(path: str) -> str:
    p = Path(path).resolve()
    return str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else path


def run_metadata() -> dict:
    """Provenance stored next to every result: code version, software stack, hardware."""
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": _git("status", "--porcelain") not in ("", "unknown"),
        "argv": [_repo_relative(sys.argv[0])] + sys.argv[1:],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def save_result(path: str | os.PathLike, result: Any, config: dict, timing: dict | None = None,
                overwrite: bool = False) -> Path:
    """Write {"config", "result", "timing", "meta"} as JSON. Refuses to overwrite unless `overwrite=True`.

    `config` must hold every argument that affects `result` (including all seeds), so the file
    is self-describing. Wall-clock numbers go in `timing`, never in `result`: `timing` and the
    provenance block `meta` are the only fields that may differ between two runs, and
    `same_result` ignores both.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"config": config, "result": result, "timing": timing, "meta": run_metadata()}, f, indent=1,
                  default=_to_jsonable)
    logging.getLogger("oms").info("wrote %s", path)
    return path


def load_result(path: str | os.PathLike) -> dict:
    with open(path) as f:
        return json.load(f)


def same_result(path_a: str | os.PathLike, path_b: str | os.PathLike) -> bool:
    """True iff two result files have identical config and result (provenance ignored)."""
    a, b = load_result(path_a), load_result(path_b)
    return a["config"] == b["config"] and a["result"] == b["result"]


def compare_dirs(ref: str | os.PathLike, new: str | os.PathLike) -> list[str]:
    """Files under `ref` (outside cache/) that are missing from `new` or differ from it.

    Result JSONs are compared with `same_result`; every other file (tables, figures, .npz) byte for byte.
    """
    ref, new = Path(ref), Path(new)
    bad = []
    for p in sorted(ref.rglob("*")):
        rel = p.relative_to(ref)
        if not p.is_file() or "cache" in rel.parts:
            continue
        q = new / rel
        ok = q.is_file() and (same_result(p, q) if p.suffix == ".json" else p.read_bytes() == q.read_bytes())
        if not ok:
            bad.append(str(rel))
    return bad


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _to_jsonable(o: Any):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serializable: {type(o)}")


if __name__ == "__main__":  # python -m oms.utils compare REF_DIR NEW_DIR
    assert len(sys.argv) == 4 and sys.argv[1] == "compare", "usage: python -m oms.utils compare REF_DIR NEW_DIR"
    ref_dir = Path(sys.argv[2])
    n_files = sum(1 for p in ref_dir.rglob("*") if p.is_file() and "cache" not in p.relative_to(ref_dir).parts)
    diffs = compare_dirs(sys.argv[2], sys.argv[3])
    print("\n".join(f"DIFFERS: {d}" for d in diffs) or f"all {n_files} files identical")
    sys.exit(1 if diffs else 0)
