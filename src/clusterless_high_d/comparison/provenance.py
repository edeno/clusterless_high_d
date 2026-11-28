"""Provenance of a comparison result: code, data, machine and settings.

The package under test is identified by its source tree, whether or not it is a
git checkout: :func:`source_tree_digest` hashes every ``.py`` file by its git
blob id, and :func:`git_tree_digest` computes the same digest from a commit, so
a copied tree (such as ``/cumulus/edeno/lowocc/pr271/pkg/src``) can be matched
to the commit it came from. ``_version.py`` is left out of both: it is generated
at install and is not tracked.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

GENERATED_FILES = frozenset({"_version.py"})
ENVIRONMENT_VARIABLES = (
    "CUDA_VISIBLE_DEVICES",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_FLAGS",
    "JAX_PLATFORMS",
    "JAX_ENABLE_X64",
    "JAX_DEFAULT_MATMUL_PRECISION",
    "NVIDIA_TF32_OVERRIDE",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "PYTHONPATH",
)


def git_blob_id(data: bytes) -> str:
    """Git's object id of a blob with these bytes (``git hash-object``)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _digest(entries: dict[str, str]) -> str:
    text = "".join(f"{blob} {path}\n" for path, blob in sorted(entries.items()))
    return hashlib.sha256(text.encode()).hexdigest()


def source_tree_digest(package_dir: str | Path) -> dict[str, Any]:
    """Digest of a package's ``.py`` files, comparable with :func:`git_tree_digest`.

    Parameters
    ----------
    package_dir : path
        The package directory (the one holding ``__init__.py``).

    Returns
    -------
    dict
        ``digest`` (hex SHA-256 over sorted ``"<blob id> <relative path>"`` lines)
        and ``n_files``.
    """
    root = Path(package_dir)
    entries = {
        f"{root.name}/{path.relative_to(root).as_posix()}": git_blob_id(path.read_bytes())
        for path in root.rglob("*.py")
        if "__pycache__" not in path.parts and path.name not in GENERATED_FILES
    }
    return {"digest": _digest(entries), "n_files": len(entries)}


def git_tree_digest(repo: str | Path, commit: str, package_path: str) -> str:
    """The :func:`source_tree_digest` a checkout of ``commit`` would have.

    Parameters
    ----------
    repo : path
        A git repository holding ``commit``.
    commit : str
    package_path : str
        The package directory inside the repository, e.g.
        ``"src/non_local_detector"``.
    """
    listing = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", commit, package_path],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    prefix = str(Path(package_path).parent)
    entries = {}
    for line in listing.splitlines():
        meta, path = line.split("\t", 1)
        if not path.endswith(".py") or Path(path).name in GENERATED_FILES:
            continue
        relative = path if prefix == "." else str(Path(path).relative_to(prefix))
        entries[relative] = meta.split()[2]
    return _digest(entries)


def git_state(path: str | Path) -> dict[str, Any] | None:
    """Commit and dirty flag of the git checkout containing ``path`` (None if not in one)."""
    directory = Path(path)
    directory = directory if directory.is_dir() else directory.parent

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(directory), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    try:
        commit = run("rev-parse", "HEAD")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return {
        "commit": commit,
        "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
        "top_level": run("rev-parse", "--show-toplevel"),
    }


def package_provenance(module: Any) -> dict[str, Any]:
    """Where an imported package came from: path, version, tree digest, git state."""
    package_dir = Path(module.__file__).parent
    return {
        "path": str(package_dir),
        "version": getattr(module, "__version__", None),
        "tree": source_tree_digest(package_dir),
        "git": git_state(package_dir),
    }


def gpu_description() -> list[dict[str, Any]]:
    """JAX devices visible to this process."""
    import jax

    return [{"platform": d.platform, "kind": getattr(d, "device_kind", "")} for d in jax.devices()]


def run_provenance(*, seeds: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Provenance of the current process.

    Parameters
    ----------
    seeds : dict
        Seeds in effect (algorithm defaults plus any set explicitly).
    extra : dict, optional
        Further fields, e.g. the dataset's sources and fingerprint.

    Returns
    -------
    dict
        Packages under test (``non_local_detector``, ``clusterless_high_d``),
        Python, JAX and NumPy versions, JAX settings, host, devices, selected
        environment variables, command line, start time, seeds and ``extra``.
    """
    import jax
    import non_local_detector
    import numpy as np

    import clusterless_high_d

    return {
        "non_local_detector": package_provenance(non_local_detector),
        "clusterless_high_d": package_provenance(clusterless_high_d),
        "python": sys.version,
        "executable": sys.executable,
        "jax": jax.__version__,
        "jaxlib": getattr(jax.lib, "__version__", None) or _distribution_version("jaxlib"),
        "numpy": np.__version__,
        "jax_default_matmul_precision": jax.config.jax_default_matmul_precision,
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "devices": gpu_description(),
        "environment": {k: os.environ[k] for k in ENVIRONMENT_VARIABLES if k in os.environ},
        "argv": list(sys.argv),
        "pid": os.getpid(),
        "started": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seeds": seeds,
        **(extra or {}),
    }


def _distribution_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def algorithm_seeds(algorithm: str, params: dict[str, Any]) -> dict[str, Any]:
    """Seed-like fit parameters in effect: the fit's defaults overridden by ``params``.

    Parameters named ``*random_state*`` or ``*seed*`` of the registered fit.
    """
    import inspect

    from non_local_detector.likelihoods import _CLUSTERLESS_ALGORITHMS

    signature = inspect.signature(_CLUSTERLESS_ALGORITHMS[algorithm].fit).parameters
    seeds = {
        name: p.default
        for name, p in signature.items()
        if ("random_state" in name or "seed" in name) and p.default is not inspect.Parameter.empty
    }
    seeds.update({k: v for k, v in params.items() if "random_state" in k or "seed" in k})
    return seeds
