"""Diagnostics on a fitted simulated mark GLM, plus PIT calibration on known mixtures."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from clusterless_high_d.comparison import diagnostics as dg
from clusterless_high_d.comparison.scoring import frozen_flat, predict_held_out


@pytest.fixture(scope="module")
def decomposition(mark_glm, recording, split):
    return dg.decompose_information(mark_glm, recording, split)


def test_per_electrode_split_is_additive(mark_glm, recording, split):
    parts = dg.per_electrode_local_split(mark_glm, recording, split)
    assert parts.shape == (recording.n_electrodes + 2,)
    full = parts[-1]
    assert full == pytest.approx(
        predict_held_out(mark_glm, recording, split).local_log_likelihood, rel=1e-9
    )
    # electrodes' spike terms + the shared no-spike term == the full Local LL (float32 sums)
    assert abs(parts[:-1].sum() - full) < 1e-6 * abs(full)
    assert np.all(parts[: recording.n_electrodes] < 0)


def test_decomposition_identity_plus_multiunit_is_full_minus_flat(decomposition):
    d = decomposition
    held = d["held_seconds"]
    full_minus_flat = (d["full"] - d["flat"]).sum(axis=1) / held
    np.testing.assert_allclose(
        d["identity"] + d["multiunit_information"], full_minus_flat, rtol=1e-12, atol=1e-12
    )
    assert d["identity"].sum() > 0 and d["multiunit_information"].sum() > 0


def test_decomposition_reproduces_the_detector_local_likelihood(
    decomposition, mark_glm, recording, split
):
    d = decomposition
    full = d["full"].sum() + d["background"]
    # float32 detector vs float64 reimplementation
    assert abs(full - d["detector_local_log_likelihood"]) < 1e-6 * abs(full)
    flat = d["flat"].sum() + d["background"]
    frozen = predict_held_out(
        frozen_flat(mark_glm, recording, split), recording, split
    ).local_log_likelihood
    assert abs(flat - frozen) < 1e-6 * abs(flat)
    assert d["n_held_spikes"].sum() == split.n_held_spikes(recording)


def test_decomposition_leaves_gaps_out(mark_glm, gapped, gapped_split):
    d = dg.decompose_information(mark_glm, gapped, gapped_split)
    full = d["full"].sum() + d["background"]
    assert abs(full - d["detector_local_log_likelihood"]) < 1e-6 * abs(full)
    assert d["n_held_spikes"].sum() == gapped_split.n_held_spikes(gapped)


def test_mark_density_difference_is_zero_for_the_same_mixtures(mark_glm, recording, split):
    result = dg.mark_density_difference(
        mark_glm, frozen_flat(mark_glm, recording, split), recording, split
    )
    assert np.all(result["identical"])
    np.testing.assert_array_equal(result["difference_per_second"], 0.0)
    assert np.all(np.isfinite(result["model_mean"]))


def _gaussian_mixture(weights, means, sds):
    """A stand-in with the MarkMixture fields marginal_pit_calibration reads."""
    means = np.asarray(means, float)
    chol = np.stack([np.diag(1.0 / np.asarray(s, float)) for s in sds])  # precision Cholesky
    return SimpleNamespace(
        weights=np.asarray(weights, float), means=means, precisions_cholesky=chol
    )


def test_marginal_pit_is_uniform_for_the_true_mixture():
    rng = np.random.default_rng(1)
    mixture = _gaussian_mixture([0.3, 0.7], [[0.0, 5.0], [4.0, -2.0]], [[1.0, 2.0], [0.5, 1.0]])
    component = rng.choice(2, 20_000, p=mixture.weights)
    sds = np.array([[1.0, 2.0], [0.5, 1.0]])
    marks = mixture.means[component] + rng.normal(size=(20_000, 2)) * sds[component]
    result = dg.marginal_pit_calibration(mixture, marks)
    assert np.all(result["ks"] < 1.63 / np.sqrt(20_000))  # 1% critical value
    # the exact marginal log score of the true model
    expected = np.mean(
        np.log(
            0.3 * np.exp(-0.5 * marks[:, 0] ** 2) / np.sqrt(2 * np.pi)
            + 0.7 * np.exp(-0.5 * ((marks[:, 0] - 4.0) / 0.5) ** 2) / (0.5 * np.sqrt(2 * np.pi))
        )
    )
    assert result["log_score"][0] == pytest.approx(expected, rel=1e-10)


def test_marginal_pit_detects_a_too_narrow_mixture():
    rng = np.random.default_rng(2)
    narrow = _gaussian_mixture([1.0], [[0.0]], [[0.5]])
    result = dg.marginal_pit_calibration(narrow, rng.normal(size=(5000, 1)))
    assert result["ks"][0] > 0.1


def test_within_unit_structure_columns(mark_glm, recording, split):
    rows = dg.within_unit_structure(mark_glm, recording, split, min_spikes=50)
    assert rows.shape[1] == 8 and len(rows) > 0
    assert set(rows[:, 0].astype(int)) <= {0, 1}
    # simulated marks do not depend on bursts or position
    assert np.all(np.abs(rows[:, 6]) < 0.5)
