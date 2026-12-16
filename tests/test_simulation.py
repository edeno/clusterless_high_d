"""Simulated sessions: fields, waveform reuse and the shared gain."""

import numpy as np
import pytest

from clusterless_high_d.simulation import (
    pick_waveforms,
    random_field,
    shared_gain,
    simulate_session,
    spatial_information,
)

LENGTH, BIN = 400.0, 0.01


@pytest.fixture(scope="module")
def recorded():
    """40 laps at 40 cm/s; two tuned units, one untuned, one too small, and unsorted spikes."""
    rng = np.random.default_rng(0)
    time = np.arange(0, 400, BIN)
    position = (40.0 * time) % LENGTH
    rates = [40 * np.exp(-0.5 * ((position - c) / 20) ** 2) for c in (100, 250)]
    rates += [np.full(time.size, 5.0), np.full(time.size, 0.02), np.full(time.size, 30.0)]
    bins = [np.repeat(np.arange(time.size), rng.poisson(r * BIN)) for r in rates]
    unit = np.repeat([0, 1, 2, 3, -1], [b.size for b in bins])
    bins = np.concatenate(bins)
    order = np.argsort(bins, kind="stable")
    speed = np.full(time.size, 40.0)
    return {
        "time": time,
        "position": position,
        "speed": speed,
        "spike_times": time[bins][order],
        "unit": unit[order],
        "length_cm": LENGTH,
    }


@pytest.fixture(scope="module")
def simulated(recorded):
    return simulate_session(np.random.default_rng(1), **recorded)


def test_random_field_has_the_requested_rate_and_information():
    occupancy = np.full(400, 1 / 400)
    for seed in range(5):
        field = random_field(np.random.default_rng(seed), occupancy, 7.0, 0.3)
        assert occupancy @ field == pytest.approx(7.0)
        assert spatial_information(field, occupancy) == pytest.approx(0.3, abs=1e-3)
    flat = random_field(np.random.default_rng(0), occupancy, 7.0, 0.0)
    np.testing.assert_allclose(flat, 7.0, rtol=1e-6)


def test_tuned_units_give_tuned_cells(simulated):
    np.testing.assert_array_equal(simulated.units, [0, 1, 2])  # unit 3 is too small
    occupancy = np.full(400, 1 / 400)
    information = [spatial_information(f, occupancy) for f in simulated.fields]
    assert min(information[:2]) > 0.4
    assert information[2] < 0.05


def test_spikes_follow_the_true_fields(recorded, simulated):
    assert np.all(np.diff(simulated.spike_times) >= 0)
    for cell, field in enumerate(simulated.fields):
        times = simulated.spike_times[simulated.cell == cell]
        place = (40.0 * times) % LENGTH
        rate = np.histogram(place, np.arange(0, 401, 20))[0] / (40 * 0.5)
        expected = field.reshape(20, 20).mean(axis=1)
        z = (rate - expected) / np.sqrt(expected / 20 + 0.05)
        assert np.abs(z).max() < 5


def test_waveforms_come_from_the_right_unit_and_never_cross_blocks(recorded, simulated):
    unit = recorded["unit"]
    for cell, name in enumerate(simulated.units):
        assert np.all(unit[simulated.source[simulated.cell == cell]] == name)
    block = lambda t: np.minimum((t / 400 * 5).astype(int), 4)  # noqa: E731
    used, donor = block(simulated.spike_times), block(recorded["spike_times"][simulated.source])
    edge = np.abs(simulated.spike_times[:, None] - 80 * np.arange(1, 5)).min(axis=1) < BIN
    np.testing.assert_array_equal(used[~edge], donor[~edge])


def test_every_spike_of_no_cell_appears_once(recorded, simulated):
    rest = np.sort(simulated.source[simulated.cell == -1])
    np.testing.assert_array_equal(rest, np.flatnonzero(~np.isin(recorded["unit"], [0, 1, 2])))


def test_pick_waveforms_reuses_only_when_it_must():
    rng = np.random.default_rng(0)
    donors, donor_block = np.arange(10), np.array([0] * 8 + [1] * 2)
    chosen = pick_waveforms(rng, np.array([0] * 8 + [1] * 3), donors, donor_block)
    np.testing.assert_array_equal(np.sort(chosen[:8]), np.arange(8))
    np.testing.assert_array_equal(chosen[8:], -1)  # two donors are too few


def test_shared_gain_recovers_a_common_rhythm_and_modulates_the_simulation(recorded):
    time, position_bin = recorded["time"], recorded["position"].astype(int)
    rhythm = 1 + 0.8 * np.sin(2 * np.pi * 2 * time)
    tuned = 200 + 150 * np.sin(2 * np.pi * position_bin / 400)
    counts = np.random.default_rng(0).poisson(tuned * rhythm * BIN)
    gain = shared_gain(counts, position_bin, np.ones(time.size, bool), 400)
    assert gain.mean() == pytest.approx(1, abs=0.02)
    assert np.corrcoef(gain, rhythm)[0, 1] > 0.75
    # the same rhythm drives every simulated cell
    out = simulate_session(np.random.default_rng(1), **recorded, gain=rhythm)
    phase = np.interp(out.spike_times, time, rhythm)
    for cell in range(-1, len(out.fields)):
        assert phase[out.cell == cell].mean() > 1.2
