"""Jobs, run directories, claims, the per-launch runner and an end-to-end run."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import textwrap

import pytest
import yaml

from clusterless_high_d.comparison.__main__ import main
from clusterless_high_d.comparison.candidates import parse_candidate
from clusterless_high_d.comparison.jobs import (
    SKIPPED_EXIT_CODE,
    Job,
    choose_slots,
    claim,
    expand_grid,
    grid_status,
    run_status,
    write_launch,
)

from .conftest import BIN, write_cache_npz


class TestJob:
    def test_run_dir_is_deterministic_and_tracks_settings(self, tmp_path):
        job = Job(dataset="d", fold=1, candidate="markglm:32")
        assert job.run_dir(tmp_path) == Job(
            dataset="d", fold=1, candidate="markglm@n_mark_components=32"
        ).run_dir(tmp_path)
        assert job.run_dir(tmp_path).parent == tmp_path / "d" / "blocked5-fold1"
        for other in (
            Job(dataset="d", fold=1, candidate="markglm:32", matmul_precision="default"),
            Job(dataset="d", fold=1, candidate="markglm:32", references=["refit"]),
            Job(dataset="d", fold=2, candidate="markglm:32"),
            Job(dataset="d", fold=1, candidate="markglm:16"),
        ):
            assert other.run_dir(tmp_path) != job.run_dir(tmp_path)

    def test_invalid_settings_raise(self):
        with pytest.raises(ValueError, match="diagnostics"):
            Job(dataset="d", fold=0, candidate="markglm:3", diagnostics=["nope"])
        with pytest.raises(ValueError, match="not allowed"):
            Job(dataset="d", fold=0, candidate="probe:3:nogeom:2:none:2", references=["refit"])
        with pytest.raises(ValueError, match="unknown family"):
            Job(dataset="d", fold=0, candidate="nope:3")

    def test_expand_grid(self):
        grid = {
            "name": "g",
            "results_root": "/r",
            "dataset": "d",
            "folds": [0, 1],
            "matmul_precision": "default",
            "candidates": [
                "markglm:3",
                {"candidate": "kde:24:2.0", "diagnostics": ["per_electrode"]},
            ],
        }
        jobs = expand_grid(grid)
        assert [(j.fold, j.candidate) for j in jobs] == [
            (0, "markglm:3"),
            (0, "kde:24:2.0"),
            (1, "markglm:3"),
            (1, "kde:24:2.0"),
        ]
        assert all(j.matmul_precision == "default" for j in jobs)
        assert jobs[1].diagnostics == ["per_electrode"] and jobs[0].diagnostics == []

    def test_a_multi_extra_grid_entry_is_one_job(self, tmp_path):
        text = "probe:32:geom:4:none:100@neighborhood_radius=130,noise_covariances=measured"
        grid = {
            "name": "g",
            "results_root": "/r",
            "dataset": "d",
            "folds": [1],
            "candidates": [text],
        }
        (job,) = expand_grid(grid)
        assert job.candidate == text
        canonical = parse_candidate(job.candidate).canonical
        assert "neighborhood_radius=130" in canonical and "noise_covariances=measured" in canonical
        single = Job(
            dataset="d", fold=1, candidate="probe:32:geom:4:none:100@neighborhood_radius=130"
        )
        assert job.tag() != single.tag()  # the digest separates them where the name is truncated

    def test_run_job_refuses_another_jobs_directory(self, tmp_path):
        from clusterless_high_d.comparison.jobs import run_job

        job = Job(dataset="d", fold=1, candidate="markglm:3")
        other = Job(dataset="d", fold=1, candidate="markglm:4").run_dir(tmp_path)
        claim(other)
        with pytest.raises(ValueError, match="not this job's tag"):
            run_job(job, other)
        assert not (other / "claim.json").exists()

    def test_claim_is_exclusive(self, tmp_path):
        run_dir = tmp_path / "a" / "b"
        assert claim(run_dir) is True
        assert claim(run_dir) is False
        assert run_status(run_dir) == "incomplete"
        (run_dir / "result.json").write_text("{}")
        assert run_status(run_dir) == "done"
        assert run_status(tmp_path / "missing") == "pending"


def test_choose_slots_respects_free_cores():
    assert (
        len(
            choose_slots(
                ["1", "2", "3", "4"],
                max_slots=3,
                threads=8,
                cpu_count=64,
                load_average=0,
                prefix="g",
            )
        )
        == 3
    )
    assert (
        len(
            choose_slots(
                ["1", "2", "3", "4"],
                max_slots=9,
                threads=8,
                cpu_count=64,
                load_average=40,
                prefix="g",
            )
        )
        == 3
    )
    assert (
        choose_slots(["1"], max_slots=3, threads=8, cpu_count=8, load_average=4, prefix="g") == []
    )
    slot = choose_slots(["cpu"], max_slots=1, threads=4, cpu_count=8, load_average=0, prefix="g")[0]
    assert slot.gpu == "cpu" and slot.name == "g-cpu-0"


def _stub_python(path):
    """A stand-in for the job's Python: records each call in the run directory."""
    path.write_text(
        textwrap.dedent("""\
        #!/bin/bash
        # called as: $PYTHON -m clusterless_high_d.comparison run-job --job <file> --run-dir <dir>
        echo "$$ $CUDA_VISIBLE_DEVICES ${JAX_PLATFORMS-unset} $OMP_NUM_THREADS" >> "$7/calls"
        sleep 0.05
        echo '{}' > "$7/result.json"
    """)
    )
    path.chmod(0o755)
    return str(path)


def test_launch_runner_shares_jobs_between_slots(tmp_path):
    jobs = [
        Job(dataset="d", fold=f, candidate=c) for f in range(3) for c in ("markglm:3", "kde:24:2.0")
    ]
    root = tmp_path / "results"
    done_dir = jobs[0].run_dir(root)
    claim(done_dir)  # claimed by an earlier launch: must be skipped
    launch_dir = write_launch(
        jobs,
        root,
        grid_name="g",
        python=_stub_python(tmp_path / "py"),
        pythonpath="",
        threads=2,
        timeout="1m",
    )
    for name in ("runner.sh", "env.sh", "jobs.tsv"):
        assert not os.stat(launch_dir / name).st_mode & stat.S_IWUSR  # read-only after launch
    subprocess.run(["bash", "-n", str(launch_dir / "runner.sh")], check=True)
    slots = [
        subprocess.Popen(["bash", str(launch_dir / "runner.sh"), str(launch_dir), f"s{i}", gpu])
        for i, gpu in enumerate(["3", "cpu"])
    ]
    assert [p.wait(timeout=60) for p in slots] == [0, 0]
    calls = {str(j.run_dir(root)): (j.run_dir(root) / "calls") for j in jobs}
    assert not calls.pop(str(done_dir)).exists()
    lines = [path.read_text().splitlines() for path in calls.values()]
    assert all(len(x) == 1 for x in lines), lines  # each job ran exactly once across both slots
    devices = {tuple(x[0].split()[1:]) for x in lines}
    assert devices <= {
        ("3", "unset", "2"),
        ("cpu", "2"),
    }  # GPU slot; CPU slot (empty CUDA_VISIBLE_DEVICES)
    status = grid_status(jobs, root)
    assert len(status["done"]) == 5 and status["incomplete"] == [str(done_dir)]
    progress = (root / "progress.log").read_text()
    assert progress.count("rc=0") == 5 and progress.count("finished launch") == 2


@pytest.fixture
def registry(session, tmp_path):
    paths = write_cache_npz(session, tmp_path)
    path = tmp_path / "datasets.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "sim": {
                    "loader": "clusterless_cache_npz",
                    "bin_seconds": BIN,
                    "place_bin_size": 2.0,
                    **paths,
                }
            }
        )
    )
    return path


def test_run_end_to_end_writes_a_complete_record(registry, tmp_path):
    root = tmp_path / "results"
    args = [
        "run",
        "--dataset",
        "sim",
        "--fold",
        "1",
        "--candidate",
        "markglm:3",
        "--results-root",
        str(root),
        "--registry",
        str(registry),
        "--diagnostics",
        "per_electrode,decomposition,mark_density,pit",
        "--save-model",
    ]
    assert main(args) == 0
    run_dir = Job(
        dataset="sim",
        fold=1,
        candidate="markglm:3",
        registry=str(registry),
        diagnostics=["per_electrode", "decomposition", "mark_density", "pit"],
        save_model=True,
    ).run_dir(root)
    record = json.loads((run_dir / "result.json").read_text())
    for name in (
        "claim.json",
        "run.log",
        "model.pkl",
        "per_electrode.npz",
        "decomposition.npz",
        "mark_density.npz",
        "pit.npz",
    ):
        assert (run_dir / name).exists(), name
    provenance = record["provenance"]
    assert (
        provenance["dataset"]["name"] == "sim" and len(provenance["dataset"]["fingerprint"]) == 64
    )
    assert len(provenance["dataset"]["sources"]) == 3
    assert len(provenance["non_local_detector"]["tree"]["digest"]) == 64
    assert provenance["seeds"] == {"mark_random_state": 0}
    assert provenance["jax_default_matmul_precision"] == "highest"
    assert record["fold"] == 1 and record["job"]["candidate"] == "markglm:3"
    assert record["candidate"]["canonical"] == "markglm@n_mark_components=3"
    for key in ("started", "finished", "host", "jax"):
        assert key in provenance
    diagnostics = record["diagnostics"]
    assert diagnostics["per_electrode"]["additivity_error"] < 1e-2
    assert abs(diagnostics["decomposition"]["reimplemented_minus_detector_local"]) < 1e-2
    local = record["references"]["frozen"]["local_information_per_second"]
    decomposition = diagnostics["decomposition"]
    assert decomposition["identity_per_second"] + decomposition[
        "multiunit_per_second"
    ] == pytest.approx(local, abs=1e-3)
    assert diagnostics["mark_density"]["identical"] == [True, True]
    # resuming: the same job is skipped
    assert main(args) == SKIPPED_EXIT_CODE
    # scoring the saved model reproduces the fitted run, and records which pickle it was
    loaded = ["run", "--dataset", "sim", "--fold", "1", "--candidate", "markglm:3"]
    loaded += ["--results-root", str(root), "--registry", str(registry)]
    loaded += ["--load-model", str(run_dir / "model.pkl")]
    assert main(loaded) == 0
    again = json.loads(
        (
            Job(
                dataset="sim",
                fold=1,
                candidate="markglm:3",
                registry=str(registry),
                load_model=str(run_dir / "model.pkl"),
            ).run_dir(root)
            / "result.json"
        ).read_text()
    )
    assert again["information_per_second"] == pytest.approx(
        record["information_per_second"], abs=1e-9
    )
    assert len(again["provenance"]["loaded_model"]["sha256"]) == 64
    # a multi-extra candidate is scored as written, under its own tag
    multi = "markglm:3@mark_random_state=1,log_rate_prior_std=1.0"
    assert (
        main(
            [
                "run",
                "--dataset",
                "sim",
                "--fold",
                "2",
                "--candidate",
                multi,
                "--results-root",
                str(root),
                "--registry",
                str(registry),
            ]
        )
        == 0
    )
    multi_dir = Job(dataset="sim", fold=2, candidate=multi, registry=str(registry)).run_dir(root)
    multi_record = json.loads((multi_dir / "result.json").read_text())
    assert multi_record["candidate"]["text"] == multi and multi_record["job"]["candidate"] == multi
    assert multi_record["candidate"]["params"] == {
        "n_mark_components": 3,
        "mark_random_state": 1,
        "log_rate_prior_std": 1.0,
    }
    assert multi_record["provenance"]["seeds"] == {"mark_random_state": 1}
    wrong = ["run", "--dataset", "sim", "--fold", "1", "--candidate", "kde:24:2.0"]
    wrong += ["--results-root", str(root), "--registry", str(registry)]
    with pytest.raises(ValueError, match="clusterless_mark_glm detector"):
        main([*wrong, "--load-model", str(run_dir / "model.pkl")])


def test_failure_is_recorded(registry, tmp_path):
    root = tmp_path / "results"
    from non_local_detector.exceptions import ValidationError

    with pytest.raises(ValidationError):
        main(
            [
                "run",
                "--dataset",
                "sim",
                "--fold",
                "0",
                "--candidate",
                "markglm:3@n_mark_componets=3",
                "--results-root",
                str(root),
                "--registry",
                str(registry),
            ]
        )
    run_dir = Job(
        dataset="sim", fold=0, candidate="markglm:3@n_mark_componets=3", registry=str(registry)
    ).run_dir(root)
    assert run_status(run_dir) == "failed"
    assert "n_mark_componets" in json.loads((run_dir / "failed.json").read_text())["traceback"]
