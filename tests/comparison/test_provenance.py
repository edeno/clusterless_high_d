"""Package tree digests and run provenance fields."""

from __future__ import annotations

import subprocess

import pytest

from clusterless_high_d.comparison.provenance import (
    algorithm_seeds,
    git_blob_id,
    git_state,
    git_tree_digest,
    run_provenance,
    source_tree_digest,
)


@pytest.fixture
def package_repo(tmp_path):
    repo = tmp_path / "repo"
    package = repo / "src" / "pkg"
    (package / "sub").mkdir(parents=True)
    (package / "__init__.py").write_text("x = 1\n")
    (package / "sub" / "mod.py").write_text("def f():\n    return 2\n")
    (package / "README.txt").write_text("not python\n")

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    return repo, package


def test_git_blob_id_matches_git(tmp_path):
    path = tmp_path / "f.py"
    path.write_bytes(b"print('hi')\n")
    expected = subprocess.run(
        ["git", "hash-object", str(path)], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert git_blob_id(path.read_bytes()) == expected


def test_tree_digest_matches_commit_and_ignores_generated_files(package_repo):
    repo, package = package_repo
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    (package / "_version.py").write_text("__version__ = '1'\n")  # generated, untracked
    (package / "sub" / "__pycache__").mkdir()
    (package / "sub" / "__pycache__" / "mod.cpython-312.py").write_text("junk")
    tree = source_tree_digest(package)
    assert tree["n_files"] == 2
    assert tree["digest"] == git_tree_digest(repo, commit, "src/pkg")
    (package / "sub" / "mod.py").write_text("def f():\n    return 3\n")
    assert source_tree_digest(package)["digest"] != tree["digest"]


def test_git_state(package_repo, tmp_path):
    repo, package = package_repo
    state = git_state(package)
    assert len(state["commit"]) == 40 and state["dirty"] is False
    (package / "__init__.py").write_text("x = 2\n")
    assert git_state(package)["dirty"] is True
    outside = tmp_path / "plain"
    outside.mkdir()
    assert git_state(outside) is None


def test_run_provenance_fields():
    record = run_provenance(seeds={"mark_random_state": 0}, extra={"dataset": {"name": "x"}})
    for key in (
        "non_local_detector",
        "clusterless_high_d",
        "jax",
        "numpy",
        "host",
        "devices",
        "jax_default_matmul_precision",
        "environment",
        "argv",
        "started",
        "seeds",
        "dataset",
    ):
        assert key in record, key
    package = record["non_local_detector"]
    assert len(package["tree"]["digest"]) == 64 and package["tree"]["n_files"] > 10
    assert package["path"].endswith("non_local_detector")


def test_algorithm_seeds_defaults_and_overrides():
    seeds = algorithm_seeds("clusterless_mark_glm", {"n_mark_components": 3})
    assert seeds == {"mark_random_state": 0}
    assert algorithm_seeds("clusterless_mark_glm", {"mark_random_state": 7}) == {
        "mark_random_state": 7
    }
