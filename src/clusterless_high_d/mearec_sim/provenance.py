"""Provenance for the MEArec simulation's manifests: file digests, package versions, git state and peak memory."""

from __future__ import annotations

import hashlib
import importlib.metadata
import resource
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path


def peak_rss_mb() -> float:
    """Peak resident memory of this process, MB (file-backed memmap pages it touched count too)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux reports kB


def file_digest(path: Path) -> str:
    """SHA-256 of one file, read in 16 MB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def tree_digest(folder: Path) -> str:
    """SHA-256 over the relative paths and contents of every file under ``folder``, in sorted order."""
    h = hashlib.sha256()
    for f in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        h.update(str(f.relative_to(folder)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def package_versions(packages: Iterable[str]) -> dict[str, str]:
    """Installed versions of ``packages``, plus Python."""
    versions = {name: importlib.metadata.version(name) for name in packages}
    versions["python"] = sys.version.split()[0]
    return versions


def git_state(path: Path) -> dict[str, object]:
    """Commit of the repository holding ``path``, and whether tracked files have uncommitted changes."""
    cwd = Path(path).resolve()
    cwd = cwd if cwd.is_dir() else cwd.parent
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {"commit": commit, "uncommitted_changes": bool(status.strip())}
