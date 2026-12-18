"""Place-field spike trains on the real path."""

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kstwo

from clusterless_high_d.mearec_sim.population import UnitTarget
from clusterless_high_d.mearec_sim.spiketrains import place_field_trains
from clusterless_high_d.simulation import GRID_CM, loop_bins, spatial_information

PATH = Path("/cumulus/edeno/lowocc/benchmark/public/data/gio053_npI3_20190421_vr/position.npz")
N_UNITS, DURATION_S, LENGTH_CM = 20, 180.0, 400.0


@pytest.fixture(scope="module")
def path():
    d = np.load(PATH)
    keep = d["time"] - d["time"][0] < DURATION_S
    return d["time"][keep], d["xy"][keep, 0], d["speed"][keep]


@pytest.fixture(scope="module")
def targets():
    rng = np.random.default_rng(0)
    return [
        UnitTarget(i, "sorted", 1200.0, 100.0, rng.uniform(5, 25), rng.uniform(0.3, 1.2))
        for i in range(N_UNITS)
    ]


def simulate(targets, path, seed=1, **kwargs):
    time, position, speed = path
    return place_field_trains(
        targets,
        position,
        time,
        speed_cm_s=speed,
        length_cm=LENGTH_CM,
        rng=np.random.default_rng(seed),
        **kwargs,
    )


@pytest.fixture(scope="module")
def sim(targets, path):
    return simulate(targets, path)


def running_context(path):
    time, position, speed = path
    n_bins = int(LENGTH_CM / GRID_CM)
    bins, _, running = loop_bins(position, speed, LENGTH_CM)
    occupancy = np.bincount(bins[running], minlength=n_bins) / running.sum()
    return bins, running, occupancy


def sample_of(path, spikes):
    time = path[0]
    return np.searchsorted((time[1:] + time[:-1]) / 2, spikes)


def test_rate_and_information_match_targets(sim, targets, path):
    trains, fields = sim.spike_times, sim.fields
    time = path[0]
    _, running, occupancy = running_context(path)
    run_s = running.sum() * np.median(np.diff(time))
    deficits = []
    for t, train, field in zip(targets, trains, fields, strict=False):
        rate = running[sample_of(path, train)].sum() / run_s
        deficits.append(1 - rate / t.rate_hz)
        assert rate == pytest.approx(t.rate_hz, rel=0.10)
        assert spatial_information(field, occupancy) == pytest.approx(t.information_bits, rel=0.15)
    print("rate deficits", np.round(deficits, 3))


def test_spikes_follow_the_field(sim, path):
    trains, fields = sim.spike_times, sim.fields
    bins, running, _ = running_context(path)
    visits = np.bincount(bins[running], minlength=fields.shape[1])
    for train, field in zip(trains, fields, strict=False):
        idx = sample_of(path, train)
        idx = idx[running[idx]]
        observed = np.bincount(bins[idx], minlength=field.size).cumsum() / idx.size
        expected = (field * visits).cumsum() / (field * visits).sum()
        p = kstwo.sf(np.abs(observed - expected).max(), idx.size)
        assert p > 0.01


def test_spike_times_are_continuous(sim):
    train = sim.spike_times[0]
    assert np.unique(np.round(train % 0.02, 6)).size > 100  # not tied to the 50 Hz samples
    assert np.unique(np.round(train % 0.001, 6)).size > 100  # nor to the 1 ms step


def test_refractory_period(sim):
    for train in sim.spike_times:
        assert np.all(np.diff(train) >= 0.002)


def test_seeded(targets, path):
    a = simulate(targets[:3], path, seed=7)
    b = simulate(targets[:3], path, seed=7)
    assert np.array_equal(a.fields, b.fields)
    assert all(np.array_equal(x, y) for x, y in zip(a.spike_times, b.spike_times, strict=False))


def test_gain_scales_the_rate(targets, path):
    base = simulate(targets[:2], path).spike_times
    half = simulate(targets[:2], path, gain=np.full(path[0].size, 0.5)).spike_times
    for x, y in zip(base, half, strict=False):
        assert y.size / x.size == pytest.approx(0.5, rel=0.1)


def test_achieved_information_is_recorded(sim, targets, path):
    _, _, occupancy = running_context(path)
    assert np.allclose(sim.running_occupancy, occupancy)
    expected = [spatial_information(f, occupancy) for f in sim.fields]
    assert np.allclose(sim.achieved_information_bits, expected)


def test_unreachable_information_is_reported_not_raised(path):
    target = UnitTarget(0, "sorted", 1200.0, 100.0, 10.0, 6.0)
    result = simulate([target], path)
    assert result.achieved_information_bits[0] < 0.95 * 6.0


def test_zero_information_target_gets_a_flat_field(path):
    """Real units whose cross-validated information is 0 (19 of 110 at 1,000-1,640 um) fire without a field."""
    sim = simulate([UnitTarget(0, "sorted", 1200.0, 100.0, 5.0, 0.0)], path)
    assert np.ptp(sim.fields[0]) < 1e-6 * sim.fields[0].max()  # flat to the bisection resolution
    assert sim.achieved_information_bits[0] == pytest.approx(0.0, abs=1e-9)
    assert sim.fields[0][0] == pytest.approx(5.0)


def test_path_without_running_is_refused(path):
    time, position, speed = path
    with pytest.raises(ValueError, match="running"):
        simulate([UnitTarget(0, "sorted", 1200.0, 100.0, 5.0, 0.5)], (time, position, 0 * speed))
