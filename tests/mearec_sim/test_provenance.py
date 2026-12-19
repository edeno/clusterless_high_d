"""The simulation manifests' provenance: git state with its diff, the uncommitted-code guard, host resources."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

from clusterless_high_d.mearec_sim.generate import real_noise_sd_uv
from clusterless_high_d.mearec_sim.provenance import (
    file_digest,
    git_state,
    host_resources,
    require_committed,
)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "src" / "sim").mkdir(parents=True)
    (root / "src" / "sim" / "gen.py").write_text("x = 1\n")
    (root / "docs").mkdir()
    (root / "docs" / "notes.md").write_text("notes\n")

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    return root


def test_git_state_records_dirty_paths_and_a_diff_digest(repo):
    clean = git_state(repo / "src" / "sim" / "gen.py")
    assert clean["uncommitted_changes"] is False and clean["dirty_paths"] == []
    (repo / "src" / "sim" / "gen.py").write_text("x = 2\n")
    first = git_state(repo / "src" / "sim" / "gen.py")
    assert first["uncommitted_changes"] is True
    assert first["dirty_paths"] == ["src/sim/gen.py"]
    (repo / "src" / "sim" / "gen.py").write_text("x = 3\n")
    second = git_state(repo / "src" / "sim" / "gen.py")
    assert len({clean["diff_sha256"], first["diff_sha256"], second["diff_sha256"]}) == 3


def test_require_committed_refuses_uncommitted_code_under_the_path(repo):
    package = repo / "src" / "sim"
    require_committed(package)
    (repo / "docs" / "notes.md").write_text("edited\n")  # outside the package: allowed
    require_committed(package)
    (package / "gen.py").write_text("x = 2\n")
    with pytest.raises(RuntimeError, match="src/sim/gen.py"):
        require_committed(package)
    require_committed(package, allow=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "--", "."], check=True)
    (package / "new.py").write_text("y = 1\n")  # untracked code would run too
    with pytest.raises(RuntimeError, match="src/sim/new.py"):
        require_committed(package)


def test_host_resources_counts_cpus_and_memory():
    host = host_resources()
    assert host["cpu_count"] >= host["cpus_usable"] >= 1
    assert host["total_ram_bytes"] > 2**28


def test_noise_target_records_the_digest_of_each_input_it_used(tmp_path):
    def det(name, y):
        path = tmp_path / f"{name}_det.npz"
        np.savez(
            path,
            channel_locations=np.column_stack([np.zeros(len(y)), y]),
            channel_ids=np.arange(len(y)) + 10 * int(name[2:]),
            cov_ch60=np.diag(np.full(len(y), 4.0)),
        )
        return path

    used, unused = det("sg1", [1000.0, 1020.0]), det("sg2", [2000.0])
    target = real_noise_sd_uv(tmp_path, (1000.0, 1640.0))
    assert target["median_sd_uv"] == 2.0
    assert target["input_sha256"] == {used.name: file_digest(used)}
    assert unused.name not in target["input_sha256"]
