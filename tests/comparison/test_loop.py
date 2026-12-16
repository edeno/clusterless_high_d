"""Loop error, count/identity split, smoother and an end-to-end decode."""

import networkx as nx
import numpy as np
import pytest

from clusterless_high_d.comparison import loop
from clusterless_high_d.comparison.candidates import parse_candidate
from clusterless_high_d.comparison.data import HeldOutSplit, build_recording
from clusterless_high_d.comparison.loop import (
    fit_position_classifier,
    loop_distance,
    score_loop_fold,
    smooth,
    split_total_count,
)
from comparison.conftest import with_gaps

PROBE = "probe:6:nogeom:full:none:20@noise_covariances=measured"


def test_loop_distance_goes_the_short_way():
    np.testing.assert_allclose(
        loop_distance([10, 395, 0, 200], [390, 5, 400, 0], 400), [20, 10, 0, 200]
    )


def test_count_and_identity_parts():
    rng = np.random.default_rng(0)
    rates = rng.uniform(5, 50, (3, 7))
    counts = rng.poisson(1.0, (20, 3))
    log_likelihood = rng.normal(size=(20, 7))
    count, identity = split_total_count(log_likelihood, counts, rates, 0.002)
    np.testing.assert_allclose(count + identity, log_likelihood)
    direct = sum(counts[4, e] * np.log(rates[e, 2]) - 0.002 * rates[e, 2] for e in range(3))
    assert count[4, 2] == pytest.approx(direct)


def test_smooth_matches_summing_over_every_path():
    rng = np.random.default_rng(1)
    likelihood, transition = rng.uniform(0.1, 1, (4, 3)), rng.dirichlet(np.ones(3), 3)
    initial = rng.dirichlet(np.ones(3))
    expected = np.zeros((4, 3))
    for path in np.ndindex(3, 3, 3, 3):
        weight = initial[path[0]] * np.prod(
            [transition[a, b] for a, b in zip(path[:-1], path[1:], strict=True)]
        )
        weight *= np.prod([likelihood[t, x] for t, x in enumerate(path)])
        expected[np.arange(4), path] += weight
    expected /= expected.sum(axis=1, keepdims=True)
    out = smooth(np.log(likelihood).astype("f4"), transition.astype("f4"), initial.astype("f4"))
    np.testing.assert_allclose(out, expected, atol=1e-5)


@pytest.fixture(scope="module")
def loop_recording():
    """100 cm loop at 25 cm/s tracked at 50 Hz; 5 cells on one 4-contact electrode."""
    rng = np.random.default_rng(0)
    tracked = np.arange(0, 100, 0.02)
    position = (25.0 * tracked) % 100
    marks, times = [], []
    fine = np.arange(0, tracked[-1], 0.002)
    for centre in (10, 30, 50, 70, 90):
        offset = loop_distance((25.0 * fine) % 100, centre, 100)
        n = rng.poisson(60 * np.exp(-0.5 * (offset / 7) ** 2) * 0.002)
        t = np.repeat(fine, n) + rng.uniform(0, 0.001, n.sum())
        times.append(t)
        marks.append(rng.uniform(40, 200, 4) + rng.normal(0, 8, (t.size, 4)))
    order = np.argsort(np.concatenate(times))
    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(100.0, 0.0))
    graph.add_edge(0, 1, distance=100.0, edge_id=0)
    return build_recording(
        name="loop",
        position_time=tracked,
        position=np.column_stack([position, np.zeros(position.size)]),
        speed=np.full(tracked.size, 25.0),
        spike_times=[np.concatenate(times)[order]],
        marks=[np.concatenate(marks)[order]],
        bin_seconds=0.002,
        environment={"place_bin_size": 4.0, "track_graph": graph, "edge_order": [(0, 1)],
                     "edge_spacing": 0.0},
        noise_covariances=[64.0 * np.eye(4)],
        position_interpolation="nearest",
    )  # fmt: skip


def test_nearest_position_does_not_invent_places_at_a_lap_jump(loop_recording):
    tracked = np.unique(np.round((25.0 * np.arange(0, 100, 0.02)) % 100, 6))
    assert np.all(np.isin(np.round(loop_recording.position[:, 0], 6), tracked))


def test_decodes_a_loop_and_agrees_with_the_package(loop_recording):
    pytest.importorskip("non_local_detector")
    from non_local_detector.likelihoods import clusterless_probe_mixture as module

    if not hasattr(module, "electrode_ground_intensity"):
        pytest.skip("this non_local_detector build has no electrode_ground_intensity")
    split = HeldOutSplit.from_recording(loop_recording, fold=2)
    candidate = parse_candidate(PROBE)
    out = score_loop_fold(candidate, loop_recording, split)
    assert set(out["decodes"]) == {"full", "count", "identity"}
    assert out["decodes"]["full"]["median_cm"] < 5
    assert out["decodes"]["identity"]["median_cm"] < 5 < out["decodes"]["count"]["median_cm"]
    assert out["loop_length_cm"] == 100
    assert out["n_scored_bins"] == split.is_held.sum()

    from non_local_detector.time_edges import time_edges_from_centers

    classifier = fit_position_classifier(candidate, loop_recording, split, 4.0)
    (run,) = split.runs
    times, marks = split.run_spikes(loop_recording, run)
    result = classifier.predict(
        times, marks, time_edges=time_edges_from_centers(loop_recording.time[run])
    )
    posterior = np.nan_to_num(result["acausal_posterior"].values)
    n = posterior.shape[1] // 2
    peak = (posterior[:, :n] + posterior[:, n:]).argmax(axis=1)
    centres = np.asarray(classifier.environments_[0].place_bin_centers_)[:, 0]
    error = loop_distance(centres[peak], loop_recording.position[run, 0], 100)
    assert np.median(error) == pytest.approx(out["decodes"]["full"]["median_cm"], abs=1e-6)


def test_a_track_that_is_not_a_single_edge_is_refused(recording, split):
    with pytest.raises(ValueError, match="exactly one edge"):
        score_loop_fold(parse_candidate(PROBE), recording, split)


def test_a_gap_in_a_loop_is_not_scored(loop_recording, monkeypatch):
    evidence = []

    def record(log_likelihood, transition, initial):
        evidence.append(np.asarray(log_likelihood))
        return smooth(log_likelihood, transition, initial)

    monkeypatch.setattr(loop, "smooth", record)
    gapped = with_gaps(loop_recording, [(45.0, 47.0)])
    split = HeldOutSplit.from_recording(gapped, fold=2)  # 40 to 60 s
    out = score_loop_fold(parse_candidate(PROBE), gapped, split)
    assert out["n_scored_bins"] == split.is_held.sum() < 9010
    assert out["decodes"]["full"]["median_cm"] < 5
    assert out["decodes"]["identity"]["median_cm"] < 5
    (run,) = split.runs
    assert len(evidence) == 3  # full, count and identity
    for log_likelihood in evidence:
        np.testing.assert_array_equal(log_likelihood[~split.is_held[run]], 0.0)
        assert np.all(np.any(log_likelihood[split.is_held[run]] != 0.0, axis=1))
