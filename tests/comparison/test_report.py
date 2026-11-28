"""Aggregation over folds, paired differences and the markdown report."""

from __future__ import annotations

import json

import numpy as np
import pytest

from clusterless_high_d.comparison.candidates import parse_candidate
from clusterless_high_d.comparison.jobs import Job
from clusterless_high_d.comparison.report import (
    group_results,
    load_results,
    markdown_report,
    mean_se,
    paired_difference,
)


def _record(text, fold, info, build="a" * 64, decomposition=None, refit=None):
    candidate = parse_candidate(text)
    references = {
        "frozen" if candidate.spec.is_component_mixture else "refit": {
            "information_per_second": info
        }
    }
    if refit is not None:
        references["refit"] = {"information_per_second": refit}
    return {
        "candidate": candidate.to_json(),
        "fold": fold,
        "scheme": "blocked",
        "n_folds": 5,
        "primary_reference": next(iter(references)),
        "information_per_second": info,
        "local_information_per_second": info - 10,
        "bits_per_spike": 0.3,
        "coverage_95": 0.86,
        "median_map_error_running": 5.0,
        "non_local_fraction_running": 0.4,
        "fit_seconds": 100.0,
        "peak_device_bytes": 8e8,
        "references": references,
        "diagnostics": {}
        if decomposition is None
        else {
            "decomposition": dict(
                zip(("identity_per_second", "multiunit_per_second"), decomposition, strict=True)
            )
        },
        "job": Job(dataset="rs58", fold=fold, candidate=text).to_json(),
        "provenance": {
            "dataset": {"name": "rs58"},
            "non_local_detector": {"tree": {"digest": build}},
        },
        "run_dir": f"/r/{text}/{fold}/{build[:3]}",
    }


def test_mean_se():
    mean, se = mean_se([1.0, 2.0, 3.0])
    assert mean == 2.0 and se == pytest.approx(1 / np.sqrt(3))
    assert np.isnan(mean_se([4.0])[1])


def test_paired_difference_uses_common_folds():
    a = {f: {"information_per_second": v} for f, v in [(0, 10.0), (1, 12.0), (2, 9.0)]}
    b = {f: {"information_per_second": v} for f, v in [(1, 11.0), (2, 10.0), (3, 0.0)]}
    d = paired_difference(a, b)
    assert d["folds"] == [1, 2] and d["differences"] == [1.0, -1.0]
    assert d["mean"] == 0.0 and d["n_better"] == 1 and d["n"] == 2


def test_builds_are_never_pooled_and_duplicates_raise():
    records = [_record("markglm:32", 0, 160.0), _record("markglm:32", 0, 170.0, build="b" * 64)]
    assert len(group_results(records)) == 2
    with pytest.raises(ValueError, match="two results"):
        group_results([_record("markglm:32", 0, 160.0), _record("markglm:32", 0, 161.0)])
    interleaved = _record("markglm:32", 3, 150.0)
    interleaved["scheme"] = "interleaved"
    assert len(group_results([_record("markglm:32", 0, 160.0), interleaved])) == 2


def test_markdown_report(tmp_path):
    records = []
    for fold, (glm, probe) in enumerate([(165.9, 180.0), (200.6, 215.3), (174.6, 170.0)]):
        records.append(
            _record("markglm:32", fold, glm, decomposition=(100.0 + fold, 70.0), refit=glm - 0.2)
        )
        records.append(_record("probe:32:geom:4:none:100@noise_covariances=measured", fold, probe))
    for record in records:
        run_dir = Job(**record["job"]).run_dir(tmp_path)
        run_dir.mkdir(parents=True)
        (run_dir / "result.json").write_text(json.dumps(record))
    loaded = load_results(tmp_path)
    assert len(loaded) == 6
    text = markdown_report(loaded, baseline="markglm:32")
    assert (
        "| rs58 | `markglm:32` | aaaaaaaaaa | highest | frozen | blocked5 | 0,1,2 | 180.4 ± 10.4"
        in text
    )
    # probe vs mark GLM: +14.1, +14.7, -4.6 -> mean 8.1, 2 of 3 folds better
    assert "frozen vs frozen | 8.1 ± 6.3 | 2/3 | f0: +14.1, f1: +14.7, f2: -4.6" in text
    assert "| rs58 | `markglm:32` | highest | 1 | 200.60 | 200.40 | +0.20 |" in text
    assert "## Identity and multiunit information" in text and "101.0 ± 0.6" in text


def test_load_results_rejects_a_mislabeled_result(tmp_path):
    record = _record("probe:32:geom:4:none:100@noise_covariances=measured", 1, 215.3)
    job = Job(**record["job"])
    # a result written under another candidate's directory
    wrong_dir = Job(dataset="rs58", fold=1, candidate="probe:32:geom:4:none:100").run_dir(tmp_path)
    wrong_dir.mkdir(parents=True)
    (wrong_dir / "result.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="not the tag"):
        load_results(tmp_path)
    # the right directory, but the record scored a different candidate than its job asked for
    (wrong_dir / "result.json").unlink()
    right_dir = job.run_dir(tmp_path)
    right_dir.mkdir(parents=True)
    record["candidate"] = parse_candidate("probe:32:geom:4:none:100").to_json()
    (right_dir / "result.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="scored candidate"):
        load_results(tmp_path)
