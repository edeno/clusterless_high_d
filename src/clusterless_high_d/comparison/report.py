"""Aggregate comparison results into tables and a markdown report.

Results are grouped by (dataset, candidate, ``non_local_detector`` build, matmul
precision, primary reference), so numbers from different package builds are
never pooled: a candidate run on two builds appears as two rows, each labelled
with its build's tree digest.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from clusterless_high_d.comparison.candidates import parse_candidate


def load_results(results_root: str | Path) -> list[dict[str, Any]]:
    """Every ``result.json`` under ``results_root``, each with its ``run_dir``.

    Raises if a result's directory name, recorded job and scored candidate disagree
    (:func:`~clusterless_high_d.comparison.jobs.check_record_matches_tag`).
    """
    from clusterless_high_d.comparison.jobs import check_record_matches_tag

    out = []
    for path in sorted(Path(results_root).rglob("result.json")):
        record = json.loads(path.read_text())
        check_record_matches_tag(record, path.parent)
        record["run_dir"] = str(path.parent)
        out.append(record)
    return out


@dataclass(frozen=True)
class GroupKey:
    """What a row of the report pools over folds."""

    dataset: str
    candidate: str  # canonical
    text: str
    build: str  # non_local_detector tree digest, first 10 hex digits
    precision: str
    reference: str
    folds: str  # scheme and fold count, e.g. "blocked5"


def group_key(record: dict[str, Any]) -> GroupKey:
    """The :class:`GroupKey` of a result record."""
    provenance = record["provenance"]
    return GroupKey(
        dataset=provenance["dataset"]["name"],
        candidate=record["candidate"]["canonical"],
        text=record["candidate"]["text"],
        build=provenance["non_local_detector"]["tree"]["digest"][:10],
        precision=record["job"]["matmul_precision"],
        reference=record["primary_reference"],
        folds=f"{record['scheme']}{record['n_folds']}",
    )


def group_results(records: Iterable[dict[str, Any]]) -> dict[GroupKey, dict[int, dict[str, Any]]]:
    """``{group: {fold: record}}``; a repeated (group, fold) raises."""
    groups: dict[GroupKey, dict[int, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        key = group_key(record)
        if record["fold"] in groups[key]:
            raise ValueError(
                f"two results for {key.text} fold {record['fold']}: "
                f"{groups[key][record['fold']]['run_dir']} and {record['run_dir']}"
            )
        groups[key][record["fold"]] = record
    return dict(groups)


def mean_se(values: Iterable[float]) -> tuple[float, float]:
    """Mean and standard error (NaN SE for one value)."""
    x = np.asarray(list(values), float)
    se = x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else np.nan
    return float(x.mean()), float(se)


def paired_difference(
    group: dict[int, dict[str, Any]],
    baseline: dict[int, dict[str, Any]],
    key: str = "information_per_second",
) -> dict[str, Any]:
    """Per-fold ``group - baseline`` on the folds both have: mean, SE, folds better."""
    folds = sorted(set(group) & set(baseline))
    differences = np.array([group[f][key] - baseline[f][key] for f in folds], float)
    if not folds:
        return {"folds": [], "mean": np.nan, "se": np.nan, "n_better": 0, "n": 0}
    mean, se = mean_se(differences)
    return {
        "folds": folds,
        "differences": differences.tolist(),
        "mean": mean,
        "se": se,
        "n_better": int((differences > 0).sum()),
        "n": len(folds),
    }


def _format(mean: float, se: float, digits: int = 1) -> str:
    if np.isnan(mean):
        return "–"
    return f"{mean:.{digits}f} ± {se:.{digits}f}" if not np.isnan(se) else f"{mean:.{digits}f}"


SUMMARY_COLUMNS = (
    ("information_per_second", "info nats/s", 1, 1.0),
    ("local_information_per_second", "Local info nats/s", 1, 1.0),
    ("bits_per_spike", "bits/spike", 3, 1.0),
    ("coverage_95", "cov95", 3, 1.0),
    ("median_map_error_running", "run err cm", 1, 1.0),
    ("non_local_fraction_running", "run non-local", 3, 1.0),
    ("fit_seconds", "fit s", 0, 1.0),
    ("peak_device_bytes", "peak GB", 1, 1e-9),
)


def _value(record: dict[str, Any], key: str, scale: float) -> float:
    value = record.get(key)
    return np.nan if value is None else float(value) * scale


def markdown_report(
    records: list[dict[str, Any]],
    *,
    baseline: str | None = None,
    title: str = "Likelihood comparison",
) -> str:
    """Markdown tables: summary, paired differences, per fold, references, decomposition.

    Parameters
    ----------
    records : list of dict
        Result records (:func:`load_results`).
    baseline : str, optional
        Candidate specification to pair every other candidate with, fold by fold,
        on the same dataset; a baseline on the same build is preferred.
    title : str, optional

    Returns
    -------
    str
    """
    groups = group_results(records)
    keys = sorted(groups, key=lambda k: (k.dataset, k.text, k.build))
    baseline_canonical = parse_candidate(baseline).canonical if baseline else None
    lines = [f"# {title}", ""]
    lines += [
        "Rows never pool across datasets, builds, precisions, primary references or fold "
        "schemes. Primary score: held-out marginal log likelihood minus the same model's position-free "
        "reference (`frozen`: the fitted mixture with each component's rate map replaced by its "
        "training-trajectory mean; `refit`: the family refit without spatial tuning), nats/s. "
        "Mean ± SE over folds. `build` is the `non_local_detector` source-tree digest.",
        "",
        "## Summary",
        "",
        "| dataset | candidate | build | precision | reference | scheme | folds | "
        + " | ".join(c[1] for c in SUMMARY_COLUMNS)
        + " |",
        "|" + "---|" * (7 + len(SUMMARY_COLUMNS)),
    ]
    for key in keys:
        group = groups[key]
        folds = sorted(group)
        cells = []
        for column, _, digits, scale in SUMMARY_COLUMNS:
            values = [_value(group[f], column, scale) for f in folds]
            cells.append(_format(*mean_se(values), digits) if not np.all(np.isnan(values)) else "–")
        lines.append(
            f"| {key.dataset} | `{key.text}` | {key.build} | {key.precision} | {key.reference} | "
            f"{key.folds} | {','.join(map(str, folds))} | " + " | ".join(cells) + " |"
        )

    if baseline_canonical:
        lines += [
            "",
            f"## Paired differences against `{baseline}`",
            "",
            "| dataset | candidate | build | references | Δ info nats/s | folds better | per-fold Δ |",
            "|---|---|---|---|---|---|---|",
        ]
        for key in keys:
            if key.candidate == baseline_canonical:
                continue
            candidates = [
                k
                for k in groups
                if k.dataset == key.dataset
                and k.folds == key.folds
                and k.precision == key.precision
                and k.candidate == baseline_canonical
            ]
            same_build = [k for k in candidates if k.build == key.build]
            if not candidates:
                continue
            base_key = (same_build or candidates)[0]
            difference = paired_difference(groups[key], groups[base_key])
            if not difference["n"]:
                continue
            marker = "" if same_build else f" (baseline build {base_key.build})"
            per_fold = ", ".join(
                f"f{f}: {d:+.1f}"
                for f, d in zip(difference["folds"], difference["differences"], strict=True)
            )
            lines.append(
                f"| {key.dataset} | `{key.text}` | {key.build}{marker} | "
                f"{key.reference} vs {base_key.reference} | "
                f"{_format(difference['mean'], difference['se'])} | {difference['n_better']}/{difference['n']} | {per_fold} |"
            )

    all_folds = sorted({f for g in groups.values() for f in g})
    lines += [
        "",
        "## Information per fold (nats/s)",
        "",
        "| dataset | candidate | build | precision | "
        + " | ".join(f"fold {f}" for f in all_folds)
        + " |",
        "|" + "---|" * (4 + len(all_folds)),
    ]
    for key in keys:
        group = groups[key]
        cells = [
            f"{group[f]['information_per_second']:.1f}" if f in group else "" for f in all_folds
        ]
        lines.append(
            f"| {key.dataset} | `{key.text}` | {key.build} | {key.precision} | "
            + " | ".join(cells)
            + " |"
        )

    cross = [
        (k, f, r) for k in keys for f, r in sorted(groups[k].items()) if len(r["references"]) > 1
    ]
    if cross:
        lines += [
            "",
            "## Reference cross-check (information nats/s by reference)",
            "",
            "| dataset | candidate | precision | fold | "
            + " | ".join(["frozen", "refit", "frozen − refit"])
            + " |",
            "|---|---|---|---|---|---|---|",
        ]
        for key, fold, record in cross:
            refs = record["references"]
            frozen = refs.get("frozen", {}).get("information_per_second", np.nan)
            refit = refs.get("refit", {}).get("information_per_second", np.nan)
            lines.append(
                f"| {key.dataset} | `{key.text}` | {key.precision} | {fold} | {frozen:.2f} | {refit:.2f} | {frozen - refit:+.2f} |"
            )

    decomposed = [
        (k, groups[k])
        for k in keys
        if any("decomposition" in r.get("diagnostics", {}) for r in groups[k].values())
    ]
    if decomposed:
        lines += [
            "",
            "## Identity and multiunit information (Local state, nats/s)",
            "",
            "| dataset | candidate | build | folds | identity | multiunit | total | per-fold identity / multiunit |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for key, group in decomposed:
            folds = [f for f in sorted(group) if "decomposition" in group[f].get("diagnostics", {})]
            identity = [
                group[f]["diagnostics"]["decomposition"]["identity_per_second"] for f in folds
            ]
            multiunit = [
                group[f]["diagnostics"]["decomposition"]["multiunit_per_second"] for f in folds
            ]
            per_fold = ", ".join(
                f"f{f}: {i:.1f} / {m:.1f}"
                for f, i, m in zip(folds, identity, multiunit, strict=True)
            )
            total = np.add(identity, multiunit)
            lines.append(
                f"| {key.dataset} | `{key.text}` | {key.build} | {','.join(map(str, folds))} | "
                f"{_format(*mean_se(identity))} | {_format(*mean_se(multiunit))} | {_format(*mean_se(total))} | {per_fold} |"
            )
    return "\n".join(lines) + "\n"
