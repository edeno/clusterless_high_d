"""Provenance for the MEArec simulation's manifests: file digests, package versions, git state, host and memory."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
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


def host_resources() -> dict[str, int]:
    """CPU count (all, and usable by this process) and total physical memory of the host, bytes."""
    usable = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else range(os.cpu_count())
    return {
        "cpu_count": os.cpu_count(),
        "cpus_usable": len(usable),
        "total_ram_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
    }


def _git(cwd: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True).stdout


def _folder(path: Path) -> Path:
    path = Path(path).resolve()
    return path if path.is_dir() else path.parent


def _status_paths(status: bytes) -> list[str]:
    """Paths of ``git status --porcelain -z`` output, relative to the repository root."""
    entries = status.decode().split("\0")
    paths, i = [], 0
    while i < len(entries) and entries[i]:
        paths.append(entries[i][3:])
        i += 2 if entries[i][0] in "RC" else 1  # a rename or copy is followed by its source path
    return paths


def git_state(path: Path) -> dict[str, object]:
    """Commit of the repository holding ``path`` and its uncommitted changes to tracked files.

    Returns
    -------
    dict
        ``commit``; ``uncommitted_changes`` (bool); ``dirty_paths``, the changed tracked files relative to the
        repository root; ``diff_sha256``, SHA-256 of ``git diff HEAD`` (binary), so a dirty run's code can be
        told from another's.
    """
    cwd = _folder(path)
    root = Path(_git(cwd, "rev-parse", "--show-toplevel").decode().strip())
    dirty = _status_paths(_git(root, "status", "--porcelain", "-z", "--untracked-files=no"))
    return {
        "commit": _git(cwd, "rev-parse", "HEAD").decode().strip(),
        "uncommitted_changes": bool(dirty),
        "dirty_paths": dirty,
        "diff_sha256": hashlib.sha256(_git(root, "diff", "HEAD", "--binary")).hexdigest(),
    }


def require_committed(path: Path, allow: bool = False) -> None:
    """Refuse to run code under ``path`` that differs from the commit.

    Changed tracked files and untracked files under ``path`` (ignored ones aside) count.

    Parameters
    ----------
    path : Path
        A folder (or a file in it) of a git repository.
    allow : bool, optional
        Run anyway; the manifest's ``git`` then records the changes.

    Raises
    ------
    RuntimeError
        Listing the uncommitted paths, unless ``allow``.
    """
    folder = _folder(path)
    changed = _status_paths(
        _git(folder, "status", "--porcelain", "-z", "--untracked-files=all", "--", ".")
    )
    if changed and not allow:
        raise RuntimeError(
            f"uncommitted changes under {folder}: {', '.join(changed)}; commit them, or allow them explicitly"
        )
