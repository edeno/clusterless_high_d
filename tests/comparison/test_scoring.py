"""Primary score and its references on a simulated recording."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from clusterless_high_d.comparison.candidates import parse_candidate
from clusterless_high_d.comparison.data import HeldOutSplit, build_recording, overlaps_interval
from clusterless_high_d.comparison.metrics import RUN_SPEED
from clusterless_high_d.comparison.scoring import (
    ReferenceCache,
    _trajectory_design,
    encoding_model,
    fit_detector,
    frozen_flat,
    predict_held_out,
    refit_reference_key,
    score_fold,
)
from clusterless_high_d.cv import contiguous_runs
from comparison.conftest import recording_from_session


@pytest.fixture(scope="module")
def mark_glm_score(recording, split, mark_glm):
    return score_fold(parse_candidate("markglm:3"), recording, split, detector=mark_glm)


def test_frozen_flat_equals_refit_flat_for_mark_glm(mark_glm_score):
    # The mark GLM fits its mixture before any rate map, so its refit flat
    # (log_rate_prior_std=1e-3) and its frozen-mark flat share the mark model and
    # differ only by the prior's residual position dependence. Tolerance: 0.05
    # nats/s against an information of about 19 nats/s (observed 0.002).
    references = mark_glm_score.record["references"]
    frozen, refit = references["frozen"], references["refit"]
    assert frozen["information_per_second"] > 5.0  # a real signal, not 0 == 0
    assert abs(frozen["information_per_second"] - refit["information_per_second"]) < 0.05
    assert (
        abs(frozen["local_information_per_second"] - refit["local_information_per_second"]) < 0.05
    )
    assert mark_glm_score.record["frozen_minus_refit_information_per_second"] == pytest.approx(
        frozen["information_per_second"] - refit["information_per_second"]
    )


def test_frozen_flat_scores_zero_against_itself(mark_glm_score, recording, split):
    flat = mark_glm_score.reference_detectors["frozen"]
    again = frozen_flat(flat, recording, split)
    a, b = predict_held_out(flat, recording, split), predict_held_out(again, recording, split)
    assert a.marginal_log_likelihood == pytest.approx(b.marginal_log_likelihood, abs=1e-6)
    assert a.local_log_likelihood == pytest.approx(b.local_log_likelihood, abs=1e-6)


def test_frozen_flat_keeps_the_mark_model_and_leaves_the_model(mark_glm, recording, split):
    before = [np.asarray(c).copy() for c in encoding_model(mark_glm)["rate_coefficients"]]
    flat = frozen_flat(mark_glm, recording, split)
    model, frozen = encoding_model(mark_glm), encoding_model(flat)
    for a, b in zip(model["mark_mixtures"], frozen["mark_mixtures"], strict=True):
        assert np.array_equal(a.weights, b.weights) and np.array_equal(a.means, b.means)
    for a, b in zip(before, model["rate_coefficients"], strict=True):
        assert np.array_equal(a, b)  # the fitted model is not modified
    for log_map in frozen["log_rate_maps"]:
        assert np.allclose(log_map, log_map[:1])  # constant over position
    total = sum(np.exp(m[0]).sum() for m in frozen["log_rate_maps"])
    assert np.allclose(frozen["summed_ground_process_intensity"], total, rtol=1e-6)


def test_score_record_fields(mark_glm_score, split, recording):
    record = mark_glm_score.record
    assert record["primary_reference"] == "frozen"
    assert (
        record["information_per_second"] == record["references"]["frozen"]["information_per_second"]
    )
    assert record["information_per_spike"] == pytest.approx(
        record["information_per_second"] * split.held_seconds / split.n_held_spikes(recording)
    )
    for key in (
        "bits_per_spike",
        "coverage_50",
        "coverage_95",
        "median_map_error_running",
        "non_local_fraction_running",
        "predict_seconds",
        "state_occupancy",
        "n_components",
    ):
        assert key in record
    assert record["n_components"] == [3, 3]
    assert sum(record["state_occupancy"].values()) == pytest.approx(1.0, abs=1e-4)


def test_refit_reference_not_allowed_for_probe(recording, split):
    with pytest.raises(ValueError, match="not allowed"):
        score_fold(
            parse_candidate("probe:3:nogeom:2:none:2"), recording, split, references=("refit",)
        )


def test_refit_reference_cache(tmp_path, recording, split, mark_glm):
    candidate = parse_candidate("markglm:3")
    cache = ReferenceCache(tmp_path)
    first = score_fold(
        candidate,
        recording,
        split,
        references=("refit",),
        detector=mark_glm,
        reference_cache=cache,
        package_digest="abc",
    )
    second = score_fold(
        candidate,
        recording,
        split,
        references=("refit",),
        detector=mark_glm,
        reference_cache=cache,
        package_digest="abc",
    )
    assert not first.record["references"]["refit"]["from_cache"]
    assert second.record["references"]["refit"]["from_cache"]
    assert second.record["information_per_second"] == first.record["information_per_second"]
    # a different package build is a different key
    key = refit_reference_key(candidate, recording.fingerprint(), split, "abc")
    assert cache.get(key) is not None
    assert (
        cache.get(refit_reference_key(candidate, recording.fingerprint(), split, "other")) is None
    )


def test_held_out_spikes_do_not_change_the_fit(recording, split, mark_glm):
    from dataclasses import replace

    training = split.training_spikes(recording)
    marks = [m.copy() for m in recording.marks]
    for m, t in zip(marks, training, strict=True):
        m[~t] += 50.0  # perturb only held-out marks
    perturbed, _ = fit_detector(
        parse_candidate("markglm:3"), replace(recording, marks=marks), split
    )
    for a, b in zip(
        encoding_model(mark_glm)["rate_coefficients"],
        encoding_model(perturbed)["rate_coefficients"],
        strict=True,
    ):
        np.testing.assert_allclose(a, b, rtol=1e-6)
    for a, b in zip(
        encoding_model(mark_glm)["mark_mixtures"],
        encoding_model(perturbed)["mark_mixtures"],
        strict=True,
    ):
        np.testing.assert_allclose(a.means, b.means, rtol=1e-6)


def test_a_declared_gap_does_not_look_like_silence(session, recording, mark_glm):
    """Without spikes in 60-84 s, the rates stay right only when the gap is declared."""
    gap = (60.0, 84.0)
    silent = [(s >= gap[0]) & (s < gap[1]) for s in session["spike_times"]]
    cut = {
        **session,
        "spike_times": [s[~g] for s, g in zip(session["spike_times"], silent, strict=True)],
        "marks": [m[~g] for m, g in zip(session["marks"], silent, strict=True)],
    }
    undeclared = recording_from_session(cut)
    observed = ~overlaps_interval(undeclared.time, undeclared.bin_seconds, [gap])
    declared = dataclasses.replace(undeclared, is_observed=observed)

    def mean_rate(rec):
        detector, _ = fit_detector(
            parse_candidate("markglm:3"), rec, HeldOutSplit.from_recording(rec, fold=1)
        )
        return np.mean(encoding_model(detector)["summed_ground_process_intensity"])

    expected = np.mean(encoding_model(mark_glm)["summed_ground_process_intensity"])
    assert mean_rate(declared) == pytest.approx(expected, rel=0.05)
    assert mean_rate(undeclared) == pytest.approx(0.75 * expected, rel=0.05)


def test_gaps_are_decoded_as_missing_and_not_scored(mark_glm, gapped, gapped_split):
    out = predict_held_out(mark_glm, gapped, gapped_split, with_metrics=True)
    # the Local likelihood has no memory, so decoding each observed stretch alone agrees
    pieces = dataclasses.replace(gapped_split, runs=contiguous_runs(gapped_split.is_held))
    assert len(pieces.runs) == 3
    alone = predict_held_out(mark_glm, gapped, pieces)
    assert out.local_log_likelihood == pytest.approx(alone.local_log_likelihood, abs=0.05)
    running = gapped_split.is_held & (gapped.speed > RUN_SPEED)
    assert out.metrics["n_running_bins"] == running.sum()
    assert sum(out.state_occupancy.values()) == pytest.approx(1.0, abs=1e-4)


def test_frozen_flat_is_flat_everywhere_for_the_eigenmode_basis(session):
    """A 2D arena mostly unvisited by the training path leaves modes undetermined."""
    time = session["time"]
    angle = 2 * np.pi * np.minimum(time, 60.0) / 60.0  # a slow loop, then still
    recording = build_recording(
        name="arena",
        position_time=time,
        position=40 + 30 * np.column_stack([np.cos(angle), np.sin(angle)]),
        speed=session["speed"],
        spike_times=session["spike_times"],
        marks=session["marks"],
        bin_seconds=0.002,
        environment={"place_bin_size": 4.0},
    )
    fold = HeldOutSplit.from_recording(recording, fold=1)
    candidate = parse_candidate("markglm:2@log_rate_smoothness_length=10.0")
    detector, _ = fit_detector(candidate, recording, fold)
    encoding = encoding_model(frozen_flat(detector, recording, fold))
    assert type(encoding["emission_design_info"]).__name__ == "EigenmodeBasis"
    design = _trajectory_design(encoding, recording, recording.time[fold.is_held][::5])
    for coefficients in encoding["rate_coefficients"]:
        log_rates = np.asarray(design, float) @ np.asarray(coefficients).T
        assert np.ptp(log_rates, axis=0).max() < 2e-3
