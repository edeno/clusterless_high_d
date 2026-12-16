import dataclasses

import numpy as np
import pytest
import yaml
from scipy.special import logsumexp

from clusterless_high_d.comparison import held_out_electrodes as hoe
from clusterless_high_d.comparison.candidates import parse_candidate
from clusterless_high_d.comparison.data import HeldOutSplit
from clusterless_high_d.comparison.jobs import Job, run_job
from clusterless_high_d.comparison.scoring import encoding_model, fit_detector, frozen_flat
from comparison.conftest import (
    recording_from_session,
    simulate_session,
    with_gaps,
    write_cache_npz,
)

IDS = [10, 11, 12, 13]
DRIVER, TARGET = [10, 12], [11, 13]


@pytest.fixture(scope="module")
def four():
    recording = recording_from_session(simulate_session(n_electrodes=4))
    return dataclasses.replace(recording, electrode_ids=IDS)


@pytest.fixture(scope="module")
def fold(four):
    return HeldOutSplit.from_recording(four, fold=1)


@pytest.fixture(scope="module")
def model(four, fold):
    return fit_detector(parse_candidate("markglm:3"), four, fold)[0]


@pytest.fixture(scope="module")
def target(model, four, fold):
    return hoe.build_target(model, four, fold, DRIVER, TARGET)


def test_alternate_electrodes_skips_excluded_before_taking_turns():
    assert hoe.alternate_electrodes([1, 2, 3, 4, 5], exclude=[2]) == ([1, 4], [3, 5])


@pytest.mark.parametrize("candidate", ["markglm:3", "kde:24:6.0"])
def test_restricted_likelihoods_add_up_to_the_whole(candidate, four, fold):
    detector, _ = fit_detector(parse_candidate(candidate), four, fold)
    run = fold.runs[0][:2000]

    def log_likelihood(electrodes):
        kept = hoe.restrict_to_electrodes(detector, electrodes)
        return hoe._log_likelihood(kept, four, electrodes, run)

    # column 1 is the No-Spike state, whose fixed rate does not split by electrode
    columns = np.r_[0, 2:102]
    whole = log_likelihood([0, 1, 2, 3])[:, columns]
    parts = (log_likelihood([0, 2]) + log_likelihood([1, 3]))[:, columns]
    np.testing.assert_allclose(parts, whole, atol=2e-2)


def test_restriction_leaves_the_original_alone(model):
    before = np.array(encoding_model(model)["summed_ground_process_intensity"])
    hoe.restrict_to_electrodes(model, [0])
    assert len(encoding_model(model)["rate_coefficients"]) == 4
    np.testing.assert_array_equal(encoding_model(model)["summed_ground_process_intensity"], before)


def test_target_parts_are_consistent(target, model, four, fold):
    rows = slice(0, 3000)
    full = target.log_likelihood("full", rows)
    np.testing.assert_allclose(
        full, target.log_likelihood("identity", rows) + target.log_likelihood("count", rows)
    )
    restricted = hoe.restrict_to_electrodes(model, [1, 3])
    direct = hoe._log_likelihood(restricted, four, [1, 3], fold.runs[0][:3000])
    np.testing.assert_allclose(full, direct, atol=1e-2)
    silent = target.n_spikes[rows] == 0
    np.testing.assert_allclose(target.log_likelihood("identity", rows)[silent], 0, atol=1e-2)
    in_runs = sum(len(fold.run_spikes(four, r)[0][e]) for r in fold.runs for e in (1, 3))
    assert target.n_spikes.sum() == in_runs


def test_predictive_log_score_matches_a_direct_sum(target):
    rng = np.random.default_rng(0)
    posterior = rng.dirichlet(np.ones(target.identity.shape[1]), size=len(target.bins))
    score = hoe.predictive_log_score(target, posterior, "identity", batch=777)
    expected = logsumexp(np.log(posterior[:50]) + target.identity[:50], axis=1)
    np.testing.assert_allclose(score[:50], expected, atol=1e-9)


def test_a_position_decoder_beats_its_flat_copy_at_finding_the_animal(target, model, four, fold):
    """With the Local state removed, only the decoder's own spikes can say where it is."""
    n_interior = len(target.layout[1])

    def score(detector):
        posterior = hoe.decode_electrodes(detector, four, fold, DRIVER)
        continuous = posterior[:, 2 : 2 + n_interior] + 1e-12
        other = np.zeros_like(posterior)
        other[:, 2 : 2 + n_interior] = continuous / continuous.sum(axis=1, keepdims=True)
        return hoe.predictive_log_score(target, other, "identity").sum()

    assert score(model) > score(frozen_flat(model, four, fold)) + 100


def test_score_decoder_ignores_the_target_spikes(target, model, four, fold):
    silent = dataclasses.replace(
        four,
        spike_times=[s if i in (0, 2) else s[:0] for i, s in enumerate(four.spike_times)],
        marks=[m if i in (0, 2) else m[:0] for i, m in enumerate(four.marks)],
    )
    with_spikes = hoe.score_decoder(target, model, four, fold, parts=["identity"])["identity"]
    without = hoe.score_decoder(target, model, silent, fold, parts=["identity"])["identity"]
    np.testing.assert_array_equal(with_spikes, without)


def test_gap_bins_are_not_scored(target, model, four):
    gapped = with_gaps(four, [(30.0, 31.0)])
    split = HeldOutSplit.from_recording(gapped, fold=1)
    with_gap = hoe.build_target(model, gapped, split, DRIVER, TARGET)
    np.testing.assert_array_equal(with_gap.bins, np.flatnonzero(split.is_held))
    same = np.isin(target.bins, with_gap.bins)
    np.testing.assert_allclose(with_gap.identity, target.identity[same], atol=1e-2)
    score = hoe.score_decoder(with_gap, model, gapped, split, parts=["identity"])["identity"]
    whole = hoe.score_decoder(
        target, model, four, HeldOutSplit.from_recording(four, 1), ["identity"]
    )
    assert score.shape == with_gap.bins.shape
    away = np.abs(with_gap.time - 30.5) > 2.5  # the gap changes the decode only nearby
    np.testing.assert_allclose(score[away], whole["identity"][same][away], atol=1e-2)

    # taken for silence, the gap would end in the No-Spike state (column 1)
    after = np.flatnonzero(with_gap.time > 31.0)[0]
    quiet = [(t > 30.0) & (t < 31.0) for t in four.spike_times]
    silenced = dataclasses.replace(
        four,
        spike_times=[t[~q] for t, q in zip(four.spike_times, quiet, strict=True)],
        marks=[m[~q] for m, q in zip(four.marks, quiet, strict=True)],
    )
    silent = hoe.decode_electrodes(model, silenced, HeldOutSplit.from_recording(four, 1), DRIVER)
    posterior = hoe.decode_electrodes(model, gapped, split, DRIVER)
    assert posterior[after, 1] < 0.1 < silent[same][after, 1]


def test_shared_rate_gain_recovers_a_shared_rate():
    rng = np.random.default_rng(0)
    n = 200_000
    shared = np.where((np.arange(n) // 500) % 2, 2.0, 0.5)
    expected = np.full(n, 0.1)
    driver = rng.poisson(0.5 * shared)
    counts = rng.poisson(expected * shared)
    training = np.arange(n) < n // 2
    gain = hoe.shared_rate_gain(driver, counts, expected, training)
    assert np.corrcoef(gain[~training], shared[~training])[0, 1] > 0.8
    assert (gain * expected)[training].sum() == pytest.approx(counts[training].sum(), rel=1e-6)


def test_poisson_regression_survives_a_column_without_counts():
    rng = np.random.default_rng(0)
    rare = np.arange(5000) < 2
    counts = np.where(rare, 0, rng.poisson(0.1, 5000))
    beta = hoe.poisson_regression(np.column_stack([np.ones(5000), rare]), counts, np.zeros(5000))
    assert np.exp(beta[0]) == pytest.approx(counts[~rare].mean(), rel=1e-2)
    assert -1 < beta[1] < 0


def test_refusals(target, model, four, fold):
    with pytest.raises(ValueError, match="both groups"):
        hoe.build_target(model, four, fold, [10, 11], [11, 13])
    with pytest.raises(ValueError, match="fold"):
        hoe.score_decoder(target, model, four, HeldOutSplit.from_recording(four, fold=2))
    with pytest.raises(ValueError, match="no electrodes"):
        hoe.decode_electrodes(model, four, fold, [99])
    with pytest.raises(ValueError, match="which electrode"):
        hoe.decode_electrodes(model, dataclasses.replace(four, electrode_ids=None), fold, DRIVER)
    other = dataclasses.replace(target, layout=(target.layout[0], target.layout[1] + 1.0))
    with pytest.raises(ValueError, match="place bins"):
        hoe.score_decoder(other, model, four, fold)


def test_score_runs_reads_harness_runs(tmp_path):
    paths = write_cache_npz(simulate_session(n_electrodes=4, duration=60.0), tmp_path)
    entry = {
        "loader": "clusterless_cache_npz",
        **paths,
        "bin_seconds": 0.002,
        "place_bin_size": 4.0,
    }
    registry = tmp_path / "datasets.yaml"
    registry.write_text(yaml.safe_dump({"simulated": entry}))
    directories = []
    for candidate in ("markglm:2", "markglm:3"):
        job = Job("simulated", 1, candidate, save_model=True, registry=str(registry))
        directories.append(tmp_path / job.tag())
        directories[-1].mkdir()
        run_job(job, directories[-1])
    out = hoe.score_runs(directories[0], directories)
    assert out["groups"] == ([0, 4], [2, 6])
    assert list(out["scores"]) == [str(d) for d in directories]
    for score in out["scores"].values():
        assert score["identity_running"]["low"] <= score["identity_running"]["per_second"]
    with open(paths["cache"], "rb") as handle:
        cache = dict(np.load(handle))
    cache["marks_0"] = cache["marks_0"] + 1
    np.savez(paths["cache"], **cache)
    with pytest.raises(ValueError, match="data changed"):
        hoe.load_run(directories[0])


def test_rate_per_second():
    time = np.arange(50_000) * 0.002
    out = hoe.rate_per_second(np.full(time.size, 0.01), time, 0.002)
    assert out["per_second"] == pytest.approx(5.0)
    assert out["low"] == pytest.approx(5.0) and out["high"] == pytest.approx(5.0)
