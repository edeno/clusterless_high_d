"""Running comparison jobs: run directories, claims, launches over hosts and GPUs.

Run directory
    Every job has one directory, ``<results_root>/<dataset>/<scheme><n_folds>-fold<k>/<tag>``,
    where ``<tag>`` is the candidate as written plus a digest of the whole job
    (candidate, references, diagnostics, precision, loaded model). It holds
    ``claim.json`` (who runs it), ``run.log``, ``result.json`` (written last,
    atomically) or ``failed.json`` (traceback), ``model.pkl`` when asked for, and
    one ``<diagnostic>.npz`` per diagnostic.
Claim
    Creating the run directory (``mkdir``, which is atomic on a shared file
    system and across hosts, unlike file locks) claims the job. A job whose
    directory exists is never started again: rerunning a grid resumes it. To
    retry an incomplete or failed job, delete its directory.
Launch
    :func:`launch` expands a grid YAML into jobs and writes a launch directory
    holding the job files, an ``env.sh`` and a copy of the runner script. Each
    slot (one GPU, or the CPU) is a tmux window that runs the runner over the
    whole job list; slots claim jobs as they go, so several slots on several
    hosts share one grid. The launch directory is never modified after it is
    written: editing the code's runner template cannot change a running job
    (bash reads scripts incrementally, so an edited running script executes
    fragments). The runner also wraps its body in a function, so bash parses it
    completely before running anything.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import math
import os
import pickle
import shlex
import shutil
import socket
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from clusterless_high_d.comparison.candidates import parse_candidate

logger = logging.getLogger(__name__)

DIAGNOSTICS = ("per_electrode", "decomposition", "mark_density", "pit", "within_unit")
SKIPPED_EXIT_CODE = 3

RUNNER_SCRIPT = r"""#!/bin/bash
# Comparison job runner, copied into this launch directory at launch time and never
# edited afterwards. usage: runner.sh <launch dir> <slot name> <gpu index or "cpu">
main() {
  local launch_dir=$1 slot=$2 gpu=$3
  source "$launch_dir/env.sh"
  local device=(-u JAX_PLATFORMS CUDA_VISIBLE_DEVICES="$gpu")  # the slot, not the caller, picks the device
  if [ "$gpu" = cpu ]; then device=(CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu); fi
  local run_dir job start rc
  while IFS=$'\t' read -r run_dir job; do
    [ -z "$run_dir" ] && continue
    mkdir "$run_dir" 2>/dev/null || continue  # claimed by another slot or an earlier launch
    start=$(date +%s)
    env "${device[@]}" \
      timeout "$JOB_TIMEOUT" nice -n 10 "$PYTHON" -m clusterless_high_d.comparison run-job \
      --job "$job" --run-dir "$run_dir" </dev/null >> "$launch_dir/$slot.log" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] $(hostname -s) $slot rc=$rc $(( $(date +%s) - start ))s $run_dir" \
      >> "$RESULTS_ROOT/progress.log"
  done < "$launch_dir/jobs.tsv"
  echo "[$(date '+%F %T')] $(hostname -s) $slot finished launch $launch_dir" >> "$RESULTS_ROOT/progress.log"
}
main "$@"
exit
"""


@dataclass(frozen=True)
class Job:
    """One candidate scored on one fold of one dataset.

    Attributes
    ----------
    dataset : str
        Registry name.
    fold, n_folds : int
    candidate : str or dict
        Candidate specification (see :func:`parse_candidate`).
    scheme : str
    references : list of str or None
        Reference kinds, primary first; None for the family's defaults.
    diagnostics : list of str
        Any of :data:`DIAGNOSTICS`.
    matmul_precision : str
        ``jax_default_matmul_precision``: ``"highest"`` (full float32), or
        ``"default"`` to leave JAX's default (TF32 on A100 GPUs).
    save_model : bool
        Pickle the fitted detector to ``model.pkl``.
    load_model : str or None
        Score a pickled, already fitted detector instead of fitting.
    registry : str or None
        Dataset registry YAML; None for the repository's default.
    reference_cache : str or None
        Directory shared by jobs for refit-reference scores.
    """

    dataset: str
    fold: int
    candidate: str | dict[str, Any]
    n_folds: int = 5
    scheme: str = "blocked"
    references: list[str] | None = None
    diagnostics: list[str] = field(default_factory=list)
    matmul_precision: str = "highest"
    save_model: bool = False
    load_model: str | None = None
    registry: str | None = None
    reference_cache: str | None = None

    def __post_init__(self) -> None:
        if unknown := sorted(set(self.diagnostics) - set(DIAGNOSTICS)):
            raise ValueError(f"unknown diagnostics {unknown}; known: {list(DIAGNOSTICS)}")
        if self.matmul_precision not in ("highest", "default", "high"):
            raise ValueError(
                f"matmul_precision {self.matmul_precision!r} not in highest/high/default"
            )
        candidate = parse_candidate(self.candidate)
        allowed = candidate.spec.references
        if self.references is not None and (bad := sorted(set(self.references) - set(allowed))):
            raise ValueError(
                f"{candidate.text}: references {bad} not allowed (allowed: {list(allowed)})"
            )

    def identity(self) -> dict[str, Any]:
        """Everything that changes the job's numbers (not where files live)."""
        return {
            "dataset": self.dataset,
            "fold": self.fold,
            "n_folds": self.n_folds,
            "scheme": self.scheme,
            "candidate": parse_candidate(self.candidate).canonical,
            "references": self.references,
            "diagnostics": sorted(self.diagnostics),
            "matmul_precision": self.matmul_precision,
            "load_model": self.load_model,
        }

    def tag(self) -> str:
        """Name of the run directory: readable canonical candidate plus the job digest."""
        digest = hashlib.sha256(json.dumps(self.identity(), sort_keys=True).encode()).hexdigest()
        readable = parse_candidate(self.candidate).slug.rsplit("-", 1)[0]
        return f"{readable}-{digest[:8]}"

    def run_dir(self, results_root: str | Path) -> Path:
        """This job's run directory under ``results_root``."""
        return (
            Path(results_root)
            / self.dataset
            / f"{self.scheme}{self.n_folds}-fold{self.fold}"
            / self.tag()
        )

    def to_json(self) -> dict[str, Any]:
        """JSON-able job."""
        return asdict(self)


def expand_grid(grid: dict[str, Any]) -> list[Job]:
    """Jobs of a grid: every fold times every candidate entry.

    The grid's top-level keys other than ``name``, ``results_root``, ``folds``
    and ``candidates`` are job defaults; a candidate entry is a candidate string,
    or a mapping with ``candidate`` and per-candidate job settings.
    """
    defaults = {
        k: v for k, v in grid.items() if k not in ("name", "results_root", "folds", "candidates")
    }
    jobs = []
    for fold in grid["folds"]:
        for entry in grid["candidates"]:
            settings = {"candidate": entry} if isinstance(entry, str) else dict(entry)
            jobs.append(Job(**{**defaults, **settings, "fold": int(fold)}))
    return jobs


# ------------------------------------------------------------------ running one job
def claim(run_dir: Path) -> bool:
    """Create ``run_dir`` (its parents as needed); False if it already exists."""
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        run_dir.mkdir()
    except FileExistsError:
        return False
    return True


def write_json_atomic(path: Path, value: Any) -> None:
    """Write JSON so a reader never sees a partial file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1, default=repr))
    os.replace(tmp, path)


def run_job(job: Job, run_dir: Path) -> dict[str, Any]:
    """Score a job into its (already claimed) run directory.

    Writes ``claim.json`` first, then ``result.json`` on success or
    ``failed.json`` with the traceback on error (and re-raises).

    Returns
    -------
    dict
        The result record.
    """
    run_dir = Path(run_dir)
    if run_dir.name != job.tag():
        raise ValueError(f"run directory {run_dir.name!r} is not this job's tag {job.tag()!r}")
    write_json_atomic(
        run_dir / "claim.json",
        {"host": socket.gethostname(), "pid": os.getpid(), "started": _now(), "job": job.to_json()},
    )
    handler = logging.FileHandler(run_dir / "run.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        record = _score_job(job, run_dir)
    except BaseException:
        write_json_atomic(
            run_dir / "failed.json", {"finished": _now(), "traceback": traceback.format_exc()}
        )
        raise
    finally:
        root.removeHandler(handler)
        handler.close()
    check_record_matches_tag(record, run_dir)
    write_json_atomic(run_dir / "result.json", record)
    return record


def check_record_matches_tag(record: dict[str, Any], run_dir: Path) -> None:
    """Raise unless a result's run directory, job and scored candidate all agree.

    The directory name must be the recorded job's tag, and the candidate the
    record was scored with must be the job's candidate (canonically).
    """
    job = Job(**record["job"])
    if Path(run_dir).name != job.tag():
        raise ValueError(f"{run_dir}: directory is not the tag {job.tag()!r} of its recorded job")
    requested = parse_candidate(job.candidate).canonical
    if record["candidate"]["canonical"] != requested:
        raise ValueError(
            f"{run_dir}: scored candidate {record['candidate']['canonical']!r} != requested {requested!r}"
        )


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _score_job(job: Job, run_dir: Path) -> dict[str, Any]:
    import jax

    from clusterless_high_d.comparison import diagnostics as dg
    from clusterless_high_d.comparison.data import DEFAULT_REGISTRY, HeldOutSplit, load_recording
    from clusterless_high_d.comparison.provenance import (
        algorithm_seeds,
        package_provenance,
        run_provenance,
    )
    from clusterless_high_d.comparison.scoring import ReferenceCache, fit_detector, score_fold

    start = time.perf_counter()
    if job.matmul_precision != "default":
        jax.config.update("jax_default_matmul_precision", job.matmul_precision)
    candidate = parse_candidate(job.candidate)
    recording = load_recording(job.dataset, job.registry or DEFAULT_REGISTRY, fold=job.fold)
    fingerprint = recording.fingerprint()
    split = HeldOutSplit.from_recording(recording, job.fold, job.n_folds, job.scheme)
    logger.info(
        "%s fold %d: %d electrodes, %d spikes, held %.0f s in %d runs; %s",
        job.dataset,
        job.fold,
        recording.n_electrodes,
        sum(len(s) for s in recording.spike_times),
        split.held_seconds,
        len(split.runs),
        candidate.text,
    )
    import non_local_detector

    package = package_provenance(non_local_detector)
    provenance = run_provenance(
        seeds=algorithm_seeds(candidate.algorithm, dict(candidate.params)),
        extra={
            "dataset": {
                "name": recording.name,
                "sources": recording.sources,
                "fingerprint": fingerprint,
            }
        },
    )
    detector = None
    if job.load_model:
        from clusterless_high_d.comparison.data import file_sha256

        with open(job.load_model, "rb") as handle:
            detector = pickle.load(handle)
        if detector.clusterless_algorithm != candidate.algorithm:
            raise ValueError(
                f"{job.load_model} holds a {detector.clusterless_algorithm} detector, "
                f"not {candidate.algorithm}"
            )
        provenance["loaded_model"] = {"path": job.load_model, "sha256": file_sha256(job.load_model)}
        logger.info("loaded %s", job.load_model)
    cache = ReferenceCache(job.reference_cache) if job.reference_cache else None
    score = score_fold(
        candidate,
        recording,
        split,
        references=tuple(job.references) if job.references else None,
        detector=detector,
        reference_cache=cache,
        package_digest=package["tree"]["digest"],
        recording_fingerprint=fingerprint,
    )
    record = score.record
    if job.save_model:
        with open(run_dir / "model.pkl", "wb") as handle:
            pickle.dump(score.detector, handle)

    def reference_detector(kind: str) -> Any:
        if kind not in score.reference_detectors:
            flat = candidate.refit_flat()
            score.reference_detectors[kind], _ = fit_detector(flat, recording, split)
        return score.reference_detectors[kind]

    summaries: dict[str, Any] = {}
    for name in job.diagnostics:
        logger.info("diagnostic %s", name)
        if name == "per_electrode":
            primary = record["primary_reference"]
            model_split = dg.per_electrode_local_split(score.detector, recording, split)
            reference_split = dg.per_electrode_local_split(
                reference_detector(primary), recording, split
            )
            np.savez(
                run_dir / f"{name}.npz",
                model=model_split,
                reference=reference_split,
                held_seconds=split.held_seconds,
            )
            summaries[name] = {
                "reference": primary,
                "information_per_second": (
                    (model_split - reference_split) / split.held_seconds
                ).tolist(),
                "additivity_error": float(abs(model_split[:-1].sum() - model_split[-1])),
            }
        elif name == "decomposition":
            result = dg.decompose_information(score.detector, recording, split)
            np.savez(run_dir / f"{name}.npz", **result)
            reimplemented = result["full"].sum() + result["background"]
            summaries[name] = {
                "identity_per_second": float(result["identity"].sum()),
                "multiunit_per_second": float(result["multiunit_information"].sum()),
                "identity_per_electrode": result["identity"].tolist(),
                "multiunit_per_electrode": result["multiunit_information"].tolist(),
                "reimplemented_minus_detector_local": float(
                    reimplemented - result["detector_local_log_likelihood"]
                ),
            }
        elif name == "mark_density":
            result = dg.mark_density_difference(
                score.detector, reference_detector("refit"), recording, split
            )
            np.savez(run_dir / f"{name}.npz", **result)
            summaries[name] = {
                "difference_per_second": float(np.nansum(result["difference_per_second"])),
                "identical": result["identical"].tolist(),
            }
        elif name == "pit":
            summaries[name] = _pit_summary(score.detector, recording, split, run_dir)
        elif name == "within_unit":
            rows = dg.within_unit_structure(score.detector, recording, split)
            np.save(run_dir / f"{name}.npy", rows)
            summaries[name] = {
                "n_components": int(len(rows)),
                "burst_effect_quantiles": np.nanquantile(rows[:, 4], [0.1, 0.5, 0.9]).tolist()
                if len(rows)
                else None,
                "in_field_effect_quantiles": np.nanquantile(rows[:, 6], [0.1, 0.5, 0.9]).tolist()
                if len(rows)
                else None,
            }
    record["diagnostics"] = summaries
    provenance["finished"] = _now()
    provenance["wall_seconds"] = time.perf_counter() - start
    record["provenance"] = provenance
    record["job"] = job.to_json()
    return record


def _pit_summary(detector: Any, recording: Any, split: Any, run_dir: Path) -> dict[str, Any]:
    from clusterless_high_d.comparison import diagnostics as dg
    from clusterless_high_d.comparison.scoring import encoding_model

    rng = np.random.default_rng(0)
    out: dict[str, Any] = {"median_ks": [], "max_ks": [], "mean_log_score": []}
    arrays = {}
    for e, (mixture, marks) in enumerate(
        zip(
            encoding_model(detector)["mark_mixtures"],
            dg.held_out_marks(recording, split),
            strict=True,
        )
    ):
        if mixture is None or len(marks) == 0:
            for key in out:
                out[key].append(None)
            continue
        subset = marks[rng.choice(len(marks), min(len(marks), 20_000), replace=False)]
        calibration = dg.marginal_pit_calibration(mixture, subset)
        arrays[f"ks_{e}"], arrays[f"log_score_{e}"] = calibration["ks"], calibration["log_score"]
        out["median_ks"].append(float(np.median(calibration["ks"])))
        out["max_ks"].append(float(calibration["ks"].max()))
        out["mean_log_score"].append(float(calibration["log_score"].mean()))
    np.savez(run_dir / "pit.npz", **arrays)
    return out


# ------------------------------------------------------------------ status
def run_status(run_dir: Path) -> str:
    """``"done"``, ``"failed"``, ``"incomplete"`` (claimed, no outcome yet) or ``"pending"``."""
    if (run_dir / "result.json").exists():
        return "done"
    if (run_dir / "failed.json").exists():
        return "failed"
    return "incomplete" if run_dir.exists() else "pending"


def grid_status(jobs: list[Job], results_root: str | Path) -> dict[str, list[str]]:
    """Run directories of a grid's jobs grouped by :func:`run_status`."""
    out: dict[str, list[str]] = {"done": [], "failed": [], "incomplete": [], "pending": []}
    for job in jobs:
        run_dir = job.run_dir(results_root)
        out[run_status(run_dir)].append(str(run_dir))
    return out


# ------------------------------------------------------------------ launching
@dataclass(frozen=True)
class Slot:
    """Where one runner runs: a name and a GPU index (or ``"cpu"``)."""

    name: str
    gpu: str


def free_gpus(max_utilization: float = 5.0, max_memory_mib: float = 200.0) -> list[str]:
    """Indices of this host's GPUs that look idle (``nvidia-smi``)."""
    output = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    free = []
    for line in output.strip().splitlines():
        index, utilization, memory = (x.strip() for x in line.split(","))
        if float(utilization) <= max_utilization and float(memory) <= max_memory_mib:
            free.append(index)
    return free


def choose_slots(
    gpus: list[str], max_slots: int, threads: int, cpu_count: int, load_average: float, prefix: str
) -> list[Slot]:
    """Slots on the given GPUs, capped by ``max_slots`` and the free CPU cores.

    Each job is mostly CPU-bound and is capped at ``threads`` threads, so at most
    ``floor((cpu_count - load_average) / threads)`` jobs start.
    """
    by_cpu = max(0, math.floor((cpu_count - load_average) / threads))
    n = min(len(gpus), max_slots, by_cpu)
    return [
        Slot(f"{prefix}-{'cpu' if g == 'cpu' else 'g' + g}-{i}", g) for i, g in enumerate(gpus[:n])
    ]


def write_launch(
    jobs: list[Job],
    results_root: str | Path,
    *,
    grid_name: str,
    python: str,
    pythonpath: str,
    threads: int,
    timeout: str,
) -> Path:
    """Write an immutable launch directory: jobs, environment, runner script.

    Returns
    -------
    Path
        ``<results_root>/launches/<grid>-<UTC time>-<host>-<pid>``.
    """
    results_root = Path(results_root).resolve()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    launch_dir = (
        results_root
        / "launches"
        / f"{grid_name}-{stamp}-{socket.gethostname().split('.')[0]}-{os.getpid()}"
    )
    (launch_dir / "jobs").mkdir(parents=True)
    lines = []
    for i, job in enumerate(jobs):
        job_path = launch_dir / "jobs" / f"{i:04d}.json"
        job_path.write_text(json.dumps(job.to_json(), indent=1))
        run_dir = job.run_dir(results_root)
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        lines.append(f"{run_dir}\t{job_path}\n")
    (launch_dir / "jobs.tsv").write_text("".join(lines))
    thread_vars = " ".join(
        f"{v}={threads}" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    )
    (launch_dir / "env.sh").write_text(
        "\n".join(
            [
                f"export PYTHON={shlex.quote(python)}",
                f"export PYTHONPATH={shlex.quote(pythonpath)}",
                f"export RESULTS_ROOT={shlex.quote(str(results_root))}",
                f"export JOB_TIMEOUT={shlex.quote(timeout)}",
                f"export {thread_vars}",
                "export XLA_PYTHON_CLIENT_PREALLOCATE=false",
                "",
            ]
        )
    )
    (launch_dir / "runner.sh").write_text(RUNNER_SCRIPT)
    for path in [
        launch_dir / "runner.sh",
        launch_dir / "env.sh",
        launch_dir / "jobs.tsv",
        *(launch_dir / "jobs").iterdir(),
    ]:
        path.chmod(0o444)
    return launch_dir


def start_slots(launch_dir: Path, slots: list[Slot], session: str) -> list[str]:
    """Start one tmux window per slot running the launch's runner; returns the commands."""
    if subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode != 0:
        subprocess.run(["tmux", "new-session", "-d", "-s", session, "-n", "idle"], check=True)
    commands = []
    for slot in slots:
        command = f"bash {shlex.quote(str(launch_dir / 'runner.sh'))} {shlex.quote(str(launch_dir))} {slot.name} {slot.gpu}"
        subprocess.run(
            ["tmux", "new-window", "-d", "-t", session, "-n", slot.name, command], check=True
        )
        commands.append(command)
    return commands


def launch(
    grid_path: str | Path,
    *,
    results_root: str | Path | None = None,
    session: str = "comparison",
    gpus: str = "auto",
    max_slots: int = 3,
    threads: int = 8,
    timeout: str = "8h",
    pythonpath: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Launch a grid on this host.

    Parameters
    ----------
    grid_path : path
        Grid YAML (see :func:`expand_grid`).
    results_root : path, optional
        Overrides the grid's ``results_root``.
    session : str, optional
        tmux session for the slot windows.
    gpus : str, optional
        ``"auto"`` (idle GPUs from ``nvidia-smi``), a comma list of indices, or
        ``"cpu"`` for one CPU-only slot per ``max_slots``.
    max_slots : int, optional
        Most slots this launch starts on this host.
    threads : int, optional
        BLAS/OpenMP threads per job.
    timeout : str, optional
        Per-job ``timeout`` duration.
    pythonpath : str, optional
        PYTHONPATH of the jobs (put the ``non_local_detector`` tree under test
        first). Defaults to the launching process's PYTHONPATH.
    dry_run : bool, optional
        Write nothing; report the jobs and slots.

    Returns
    -------
    dict
        Launch directory, slots, job counts by status before launching.
    """
    grid = yaml.safe_load(Path(grid_path).read_text())
    root = Path(results_root or grid["results_root"])
    jobs = expand_grid(grid)
    status = {k: len(v) for k, v in grid_status(jobs, root).items()}
    if gpus == "auto":
        gpu_list = free_gpus()
    elif gpus == "cpu":
        gpu_list = ["cpu"] * max_slots
    else:
        gpu_list = [g.strip() for g in gpus.split(",") if g.strip()]
    load = os.getloadavg()[0]
    slots = choose_slots(gpu_list, max_slots, threads, os.cpu_count() or 1, load, grid["name"])
    report: dict[str, Any] = {
        "grid": grid["name"],
        "n_jobs": len(jobs),
        "status_before": status,
        "candidate_gpus": gpu_list,
        "load_average": load,
        "slots": [asdict(s) for s in slots],
    }
    if dry_run or not slots or status["pending"] == 0:
        return report
    launch_dir = write_launch(
        jobs,
        root,
        grid_name=grid["name"],
        python=sys.executable,
        pythonpath=pythonpath if pythonpath is not None else os.environ.get("PYTHONPATH", ""),
        threads=threads,
        timeout=timeout,
    )
    shutil.copy(grid_path, launch_dir / "grid.yaml")
    report["launch_dir"] = str(launch_dir)
    report["commands"] = start_slots(launch_dir, slots, session)
    write_json_atomic(launch_dir / "launch.json", report)
    return report


def wait_for_results(
    host: str,
    run_dirs: list[str],
    *,
    poll_seconds: float = 300.0,
    ssh_timeout: int = 20,
    max_hours: float = 24.0,
) -> dict[str, list[str]]:
    """Wait from another machine until every run directory has a result or a failure.

    An ssh error or timeout is logged and retried at the next poll; it never
    counts as an outcome.

    Returns
    -------
    dict
        ``{"done": [...], "failed": [...], "unfinished": [...]}`` at the end.
    """
    deadline = time.monotonic() + max_hours * 3600
    script = (
        "for d in " + " ".join(shlex.quote(d) for d in run_dirs) + "; do "
        'if [ -e "$d/result.json" ]; then echo "done $d"; '
        'elif [ -e "$d/failed.json" ]; then echo "failed $d"; '
        'else echo "unfinished $d"; fi; done'
    )
    while True:
        try:
            output = subprocess.run(
                ["ssh", "-o", f"ConnectTimeout={ssh_timeout}", "-o", "BatchMode=yes", host, script],
                capture_output=True,
                text=True,
                timeout=ssh_timeout * 6,
            )
            if output.returncode != 0:
                raise RuntimeError(output.stderr.strip())
        except (subprocess.TimeoutExpired, RuntimeError) as error:
            logger.warning("status poll of %s failed (%s); retrying", host, error)
        else:
            state: dict[str, list[str]] = {"done": [], "failed": [], "unfinished": []}
            for line in output.stdout.splitlines():
                kind, _, path = line.partition(" ")
                state[kind].append(path)
            logger.info("%s", {k: len(v) for k, v in state.items()})
            if not state["unfinished"] or time.monotonic() > deadline:
                return state
        time.sleep(poll_seconds)
