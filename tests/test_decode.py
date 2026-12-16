"""ContFrag decodes of a simulated 2D session (no Spyglass)."""

import numpy as np
import pandas as pd
import pytest

from clusterless_high_d import evaluation
from clusterless_high_d.cv import nested_cv_bandwidth
from clusterless_high_d.decode import compute_ahead_behind_distance, run_contfrag_decode


@pytest.fixture(scope="module")
def session():
    """An animal circling a 60 cm arena past 12 place cells on 3 probes."""
    rng = np.random.default_rng(0)
    time = 1_764_798_338.0 + np.arange(0, 60, 0.004)
    angle = 2 * np.pi * (time - time[0]) / 10
    position = 30 + 25 * np.column_stack([np.cos(angle), np.sin(angle)])
    velocity = np.gradient(position, 0.004, axis=0)
    position_info = pd.DataFrame(
        {
            "position_x": position[:, 0],
            "position_y": position[:, 1],
            "velocity_x": velocity[:, 0],
            "velocity_y": velocity[:, 1],
            "speed": np.hypot(*velocity.T),
        },
        index=pd.Index(time, name="time"),
    )
    units, probes, marks = [], [], []
    for _ in range(3):
        probe_times, probe_marks = [], []
        for _ in range(4):
            field = rng.uniform(0, 2 * np.pi)
            centre = 30 + 25 * np.array([np.cos(field), np.sin(field)])
            distance = np.linalg.norm(position - centre, axis=1)
            spikes = rng.poisson(0.004 * (0.5 + 60 * np.exp(-0.5 * (distance / 6) ** 2)))
            units.append(np.repeat(time, spikes) + rng.uniform(-0.002, 0.002, spikes.sum()))
            units[-1].sort()
            probe_times.append(units[-1])
            probe_marks.append(rng.uniform(50, 300, 4) + rng.normal(0, 8, (spikes.sum(), 4)))
        order = np.argsort(np.concatenate(probe_times))
        probes.append(np.concatenate(probe_times)[order])
        marks.append(np.concatenate(probe_marks)[order])
    spikes = {
        "CA1": {
            "sorted": {"spike_times": units},
            "clusterless": {"spike_times": probes, "waveform_features": marks},
        }
    }
    return position_info, spikes


@pytest.mark.parametrize("modality", ["sorted", "clusterless"])
def test_decode_follows_the_animal_on_held_out_time(session, modality):
    position_info, spikes = session
    held_out = np.arange(len(position_info)) >= 2 * len(position_info) // 3
    results, _, env = run_contfrag_decode(
        position_info, spikes, "CA1", modality, is_training=~held_out
    )
    assert results.sizes["time"] == len(position_info)
    np.testing.assert_allclose(results.time, position_info.index, atol=1e-6)
    posterior, axes, _ = evaluation.extract_position_posterior(results)
    animal = position_info[["position_x", "position_y"]].to_numpy()
    errors = evaluation.decode_error(posterior, axes, animal)["errors"]
    assert np.median(errors[held_out]) < 5
    signed = compute_ahead_behind_distance(results, env, position_info)
    assert np.isnan(signed).mean() < 0.01
    assert np.nanmedian(np.abs(signed[held_out])) < 6


def test_decode_accepts_uneven_and_missing_samples(session):
    position_info, spikes = session
    time = position_info.index.to_numpy()
    kept = (time < time[0] + 30) | (time > time[0] + 31.2)
    jitter = np.random.default_rng(1).uniform(-0.0005, 0.0005, kept.sum())
    uneven = position_info[kept].set_axis(time[kept] + jitter)
    results, _, _ = run_contfrag_decode(uneven, spikes, "CA1", "sorted")
    np.testing.assert_array_equal(results.time, uneven.index)
    posterior, axes, _ = evaluation.extract_position_posterior(results)
    animal = uneven[["position_x", "position_y"]].to_numpy()
    errors = evaluation.decode_error(posterior, axes, animal)["errors"]
    after_gap = uneven.index > time[0] + 31.2
    assert np.median(errors[after_gap]) < 5


def test_nested_cv_prefers_a_sensible_bandwidth(session):
    position_info, spikes = session
    out = nested_cv_bandwidth(
        position_info,
        spikes,
        "CA1",
        "sorted",
        [{"position_std": 4.0}, {"position_std": 40.0}],
        outer_splits=2,
        inner_splits=2,
    )
    assert out["selected"] == [{"position_std": 4.0}] * 2
    assert out["mean_test_error"] < 6
