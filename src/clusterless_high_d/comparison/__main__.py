"""Command line: ``python -m clusterless_high_d.comparison <command>``.

run       score one candidate on one fold (claims its run directory itself)
run-job   score a job file into an already claimed run directory (used by the runner)
launch    start a grid's slots in tmux on this host
status    count a grid's jobs by outcome
wait      poll another host until a grid's jobs finish (tolerates ssh failures)
report    aggregate results into a markdown report
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

from clusterless_high_d.comparison.jobs import (
    DIAGNOSTICS,
    SKIPPED_EXIT_CODE,
    Job,
    claim,
    expand_grid,
    grid_status,
    launch,
    run_job,
    run_status,
    wait_for_results,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m clusterless_high_d.comparison",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="score one candidate on one fold")
    run.add_argument("--dataset", required=True)
    run.add_argument("--fold", type=int, required=True)
    run.add_argument("--candidate", required=True, help="candidate specification")
    run.add_argument("--results-root", required=True)
    run.add_argument("--n-folds", type=int, default=5)
    run.add_argument("--scheme", default="blocked")
    run.add_argument(
        "--references", default=None, help="comma list, primary first (default: the family's)"
    )
    run.add_argument("--diagnostics", default="", help=f"comma list of {','.join(DIAGNOSTICS)}")
    run.add_argument(
        "--matmul-precision", default="highest", choices=["highest", "high", "default"]
    )
    run.add_argument("--save-model", action="store_true")
    run.add_argument("--load-model", default=None)
    run.add_argument("--registry", default=None)
    run.add_argument("--reference-cache", default=None)

    run_job_parser = commands.add_parser(
        "run-job", help="score a job file into a claimed run directory"
    )
    run_job_parser.add_argument("--job", required=True)
    run_job_parser.add_argument("--run-dir", required=True)

    launch_parser = commands.add_parser("launch", help="start a grid on this host")
    launch_parser.add_argument("grid")
    launch_parser.add_argument("--results-root", default=None)
    launch_parser.add_argument("--session", default="comparison")
    launch_parser.add_argument(
        "--gpus", default="auto", help="auto, cpu, or a comma list of indices"
    )
    launch_parser.add_argument("--max-slots", type=int, default=3)
    launch_parser.add_argument("--threads", type=int, default=8)
    launch_parser.add_argument("--timeout", default="8h")
    launch_parser.add_argument("--pythonpath", default=None)
    launch_parser.add_argument("--dry-run", action="store_true")

    status = commands.add_parser("status", help="count a grid's jobs by outcome")
    status.add_argument("grid")
    status.add_argument("--results-root", default=None)
    status.add_argument("--list", action="store_true", help="also list run directories")

    wait = commands.add_parser("wait", help="poll a host until a grid's jobs finish")
    wait.add_argument("grid")
    wait.add_argument("--host", required=True)
    wait.add_argument("--results-root", default=None)
    wait.add_argument("--poll-seconds", type=float, default=300.0)
    wait.add_argument("--max-hours", type=float, default=24.0)

    report = commands.add_parser("report", help="aggregate results into markdown")
    report.add_argument("results_root")
    report.add_argument("--baseline", default=None, help="candidate to pair against")
    report.add_argument("--dataset", default=None)
    report.add_argument("--title", default="Likelihood comparison")
    report.add_argument("--out", default=None, help="write the report here (default stdout)")
    return parser


def _grid(path: str, results_root: str | None) -> tuple[list[Job], Path]:
    grid = yaml.safe_load(Path(path).read_text())
    return expand_grid(grid), Path(results_root or grid["results_root"])


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the exit code."""
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(message)s", stream=sys.stdout
    )
    if args.command == "run":
        job = Job(
            dataset=args.dataset,
            fold=args.fold,
            candidate=args.candidate,
            n_folds=args.n_folds,
            scheme=args.scheme,
            references=args.references.split(",") if args.references else None,
            diagnostics=[d for d in args.diagnostics.split(",") if d],
            matmul_precision=args.matmul_precision,
            save_model=args.save_model,
            load_model=args.load_model,
            registry=args.registry,
            reference_cache=args.reference_cache,
        )
        run_dir = job.run_dir(args.results_root)
        if not claim(run_dir):
            print(f"{run_dir} exists ({run_status(run_dir)}); delete it to rerun")
            return SKIPPED_EXIT_CODE
        print(run_dir)
        record = run_job(job, run_dir)
        print(json.dumps({k: record[k] for k in ("information_per_second", "primary_reference")}))
        return 0
    if args.command == "run-job":
        job = Job(**json.loads(Path(args.job).read_text()))
        run_job(job, Path(args.run_dir))
        return 0
    if args.command == "launch":
        print(
            json.dumps(
                launch(
                    args.grid,
                    results_root=args.results_root,
                    session=args.session,
                    gpus=args.gpus,
                    max_slots=args.max_slots,
                    threads=args.threads,
                    timeout=args.timeout,
                    pythonpath=args.pythonpath,
                    dry_run=args.dry_run,
                ),
                indent=1,
            )
        )
        return 0
    if args.command == "status":
        jobs, root = _grid(args.grid, args.results_root)
        status = grid_status(jobs, root)
        print(json.dumps(status if args.list else {k: len(v) for k, v in status.items()}, indent=1))
        return 0
    if args.command == "wait":
        jobs, root = _grid(args.grid, args.results_root)
        state = wait_for_results(
            args.host,
            [str(j.run_dir(root)) for j in jobs],
            poll_seconds=args.poll_seconds,
            max_hours=args.max_hours,
        )
        print(json.dumps({k: len(v) for k, v in state.items()}))
        return 0 if not state["unfinished"] else 1
    if args.command == "report":
        from clusterless_high_d.comparison.report import load_results, markdown_report

        records = load_results(args.results_root)
        if args.dataset:
            records = [r for r in records if r["provenance"]["dataset"]["name"] == args.dataset]
        text = markdown_report(records, baseline=args.baseline, title=args.title)
        if args.out:
            Path(args.out).write_text(text)
        else:
            print(text)
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    sys.exit(main())
