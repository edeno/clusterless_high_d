"""Mark alignment and noise covariance on synthetic traces with a known covariance."""

from __future__ import annotations

import numpy as np
import pytest

from clusterless_high_d.comparison.noise import mark_alignment, nearest_index, noise_covariance

FS = 30_000.0


@pytest.fixture(scope="module")
def traces():
    rng = np.random.default_rng(0)
    n, n_channels = 600_000, 3
    true = np.array([[100.0, 40.0, 10.0], [40.0, 80.0, 20.0], [10.0, 20.0, 50.0]])
    x = rng.normal(size=(n, n_channels)) @ np.linalg.cholesky(true).T
    t = np.arange(n) / FS
    spike_samples = np.sort(rng.choice(np.arange(100, n - 100), 400, replace=False))
    waveform = np.array([0.2, 0.6, 1.0, 0.6, 0.2])[:, None] * np.array([-300.0, -150.0, -60.0])
    for s in spike_samples:
        x[s - 2 : s + 3] += waveform
    marks = x[spike_samples]
    return {"x": x, "t": t, "true": true, "spikes": t[spike_samples], "marks": marks}


def test_nearest_index():
    times = np.array([0.0, 1.0, 2.0])
    assert nearest_index(times, np.array([-1.0, 0.4, 0.6, 1.5, 9.0])).tolist() == [0, 0, 1, 1, 2]


def test_alignment_finds_offset_zero(traces):
    result = mark_alignment(traces["x"], traces["t"], traces["spikes"][:100], traces["marks"][:100])
    assert result["best_offset"] == 0
    zero = result["by_offset"][0]
    assert zero["corr"] == pytest.approx(1.0) and zero["median_ratio"] == pytest.approx(1.0)
    assert zero["max_abs_diff"] == 0.0
    assert result["by_offset"][2]["corr"] < 0.99
    assert result["max_time_mismatch_s"] == 0.0


def test_alignment_detects_a_shift(traces):
    shifted = traces["x"][np.searchsorted(traces["t"], traces["spikes"][:100]) + 1]
    result = mark_alignment(traces["x"], traces["t"], traces["spikes"][:100], shifted)
    assert result["best_offset"] == 1


def test_noise_covariance_recovers_truth_away_from_spikes(traces):
    rng = np.random.default_rng(1)
    covariance, report = noise_covariance(
        traces["x"],
        traces["t"],
        traces["spikes"],
        [[0.0, traces["t"][-1]]],
        (traces["t"][0], traces["t"][-1]),
        rng,
        n_windows=200,
        window=1500,
        n_samples=50_000,
    )
    # 50k samples: SE of a variance ~ var * sqrt(2 / n) ~ 0.6%
    np.testing.assert_allclose(covariance, traces["true"], rtol=0.05, atol=2.0)
    assert report["n_samples"] == 50_000
    assert report["frac_in_valid"] == 1.0
    assert report["frac_kept"] < 1.0  # samples near spikes were dropped


def test_valid_intervals_restrict_sampling(traces):
    rng = np.random.default_rng(2)
    _, report = noise_covariance(
        traces["x"],
        traces["t"],
        traces["spikes"],
        [[0.0, 5.0]],
        (traces["t"][0], traces["t"][-1]),
        rng,
        n_windows=100,
        window=1000,
        n_samples=1000,
    )
    assert 0.1 < report["frac_in_valid"] < 0.4  # 5 s of a 20 s span
