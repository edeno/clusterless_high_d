"""Hash information share and depth diagnostics: checks on simulated spikes, and the port reproduces
``public/shank/hash_info.py`` and ``depth_test.py`` logs on real gio053 from the stored fits."""

import json
import re

import jax.numpy as jnp
import numpy as np
import pytest

from clusterless_high_d.comparison.depth_and_hash import (
    acausal_position_posterior,
    amplitude_depth_groups,
    group_evidence,
    hash_information_share,
    information_by_depth,
    information_rate,
    information_table,
    map_agreement_by_depth,
    match_to_sorted_units,
    near_sorted_detection,
    pair_detections_to_planted,
    spike_information_bits,
    training_occupancy,
)
from clusterless_high_d.comparison.evidence_weight import total_rate
from clusterless_high_d.comparison.loop import smooth

from .conftest import GIO053_SHANK, PUBLIC, real_gio053

BIN = 0.002


def test_match_to_sorted_units_takes_the_nearest_spike_in_reach():
    time = np.array([1.0, 1.0001, 2.0, 3.0, 4.0, 5.0])
    depth = np.array([100.0, 100.0, 100.0, 300.0, 100.0, 100.0])
    a = np.r_[np.linspace(0.1, 0.9, 60), 1.0002, 2.0004, 3.0, 5.0001]  # 2.0004 is out of reach
    b = np.r_[np.linspace(0.1, 0.9, 60), 1.0001, 4.0002, 5.0001]  # ties at 5.0001 go to a
    c = np.r_[1.0, 2.0]  # too few spikes
    label = match_to_sorted_units(
        time, depth, [a, b, c], [120.0, 150.0, 100.0], [7, 8, 9], window=(0.0, 6.0)
    )
    np.testing.assert_array_equal(label, [8, 8, -1, -1, 8, 7])


def test_near_sorted_detection_looks_within_time_and_depth():
    time = np.array([0.0, 0.0005, 0.0009, 0.0030, 0.0031])
    depth = np.array([100.0, 150.0, 400.0, 100.0, 100.0])
    is_sorted = np.array([True, False, False, False, True])
    np.testing.assert_array_equal(
        near_sorted_detection(time, depth, is_sorted), [False, True, False, True, False]
    )


@pytest.fixture(scope="module")
def place_and_flat_spikes() -> dict:
    """Independent Poisson spikes on a 20-bin loop: 6 place components whose rates sum to 60 Hz
    everywhere and 4 flat components at 10 Hz each, so the summed rate is the same everywhere."""
    rng = np.random.default_rng(0)
    n_positions, dwell = 20, 50
    bin_position = np.tile(np.repeat(np.arange(n_positions), dwell), 300)
    x = np.arange(n_positions)
    centre = np.linspace(0, n_positions, 6, endpoint=False)
    shape = np.exp(np.cos(2 * np.pi * (x[None] - centre[:, None]) / n_positions))
    rates = np.r_[60.0 * shape / shape.sum(0), np.full((4, n_positions), 10.0)]
    count = rng.poisson(rates[:, bin_position] * BIN)
    component, spike_bin = np.nonzero(count)
    repeats = count[component, spike_bin]
    component, spike_bin = np.repeat(component, repeats), np.repeat(spike_bin, repeats)
    order = np.argsort(spike_bin, kind="stable")
    return {
        "rates": rates,
        "component": component[order],
        "spike_bin": spike_bin[order],
        "bin_position": bin_position,
        "occupancy": np.full(n_positions, 1 / n_positions),
        "seconds": bin_position.size * BIN,
    }


def test_hash_share_on_simulated_spikes(place_and_flat_spikes):
    s = place_and_flat_spikes
    log_rates = np.log(s["rates"])
    bits = spike_information_bits(
        log_rates[s["component"]],
        total_rate(log_rates),
        s["bin_position"][s["spike_bin"]],
        s["occupancy"],
    )
    is_sorted = s["component"] < 6
    running = np.ones(len(bits), bool)
    time = s["spike_bin"] * BIN
    share = hash_information_share(bits, is_sorted, running, time, s["seconds"])

    np.testing.assert_allclose(bits[~is_sorted], 0, atol=1e-12)  # a flat component says nothing
    assert abs(share["hash_share"]) < 1e-9
    assert share["all"][2] == pytest.approx(bits.sum() / s["seconds"])
    assert share["sorted"][3] == pytest.approx(is_sorted.sum() / s["seconds"])
    # mean bits per place spike against the mutual information of place component and position
    p = s["rates"][:6] / s["rates"][:6].sum()
    expected = (p * np.log2(p / p.sum(1, keepdims=True) / p.sum(0, keepdims=True))).sum()
    mean, error, _, _ = share["sorted"]
    assert abs(mean - expected) < 3 * error  # target


def test_pair_detections_to_planted_gives_each_planted_spike_one_detection():
    planted = np.array([1.0, 2.0, 3.0, 3.0002])
    # 1.0: a main detection and an earlier double; 2.0: none in reach; 3.0 and 3.0002 claim the
    # same detection; 5.0 is unexplained
    detections = np.array([0.9997, 1.00003, 2.0007, 3.0001, 5.0])
    paired, near = pair_detections_to_planted(detections, planted, tolerance_s=5e-4)
    np.testing.assert_array_equal(paired, [False, True, False, True, False])
    np.testing.assert_array_equal(near, [True, True, False, True, False])


def test_information_table_reports_empty_groups_without_rates():
    amplitude = np.array([70.0, 90.0, 120.0, 200.0, 75.0])
    is_sorted = np.array([True, True, False, False, False])
    near = np.array([False, False, True, False, False])
    bits = np.array([1.0, 2.0, 0.5, 0.25, 0.0])
    table = information_table(
        bits, is_sorted, near, amplitude, np.ones(5, bool), np.arange(5.0), 2.0
    )
    assert table["all"] == information_rate(bits, np.ones(5, bool), np.arange(5.0), 2.0)
    assert table["hash, not near a sorted spike"][3] == 1.0  # two spikes over 2 s
    mean, error, per_second, per_second_spikes = table["sorted 150-9999"]
    assert np.isnan(mean) and np.isnan(error) and per_second == 0 and per_second_spikes == 0


def test_information_rate_counts_only_its_group():
    bits = np.array([1.0, 2.0, 3.0, 4.0])
    time = np.array([1.0, 2.0, 15.0, 16.0])
    mean, error, per_second, spikes = information_rate(
        bits, np.array([True, False, True, True]), time, running_seconds=2.0
    )
    assert (mean, per_second, spikes) == (8 / 3, 4.0, 1.5)
    # blocks [0, 10) s and [10, 20) s: sums 1 and 7 over 1 and 2 spikes
    assert error == pytest.approx(np.sqrt((1 - mean) ** 2 + (7 - 2 * mean) ** 2) / 3)


def test_training_occupancy_skips_the_held_span_and_slow_samples():
    t = np.arange(10.0)
    position = np.array([0, 0, 3, 3, 3, 6, 6, 9, 9, 9], float)
    speed = np.array([5, 5, 5, 1, 5, 5, 5, 5, 5, np.nan])
    occupancy = training_occupancy(t, position, speed, (5.0, 7.0), [0.0, 3.0, 6.0, 9.0], stride=1)
    np.testing.assert_allclose(occupancy, [2 / 6, 2 / 6, 0, 2 / 6])


def test_group_evidence_sums_each_group_per_bin():
    rng = np.random.default_rng(2)
    evidence = rng.normal(size=(500, 7))
    spike_bin = rng.integers(0, 30, 500)
    amplitude = rng.uniform(60, 200, 500)
    depth = rng.uniform(0, 3000, 500)
    group = amplitude_depth_groups(amplitude, depth)
    summed, count = group_evidence(evidence, spike_bin, group, 12, 30)
    g, b = 7, 11
    members = (group == g) & (spike_bin == b)
    np.testing.assert_allclose(summed[g, b], evidence[members].sum(0), rtol=1e-6)
    assert count[g, b] == members.sum()
    assert count.sum() == 500
    band = (amplitude >= 100) & (amplitude < 150) & (depth >= 1000) & (depth < 2200)
    assert band.any() and (group[band] == 7).all()  # 100-150 uV, 1.0-2.2 mm


def test_numpy_smoother_matches_the_jax_smoother():
    rng = np.random.default_rng(3)
    n_bins, n_time = 12, 200
    transition = rng.random((2 * n_bins, 2 * n_bins)) ** 4
    transition /= transition.sum(1, keepdims=True)
    initial = rng.random(2 * n_bins)
    evidence = rng.normal(scale=2.0, size=(n_time, n_bins))
    ours = acausal_position_posterior(evidence, transition, initial)
    theirs = np.asarray(
        smooth(
            jnp.asarray(np.c_[evidence, evidence], jnp.float32),
            jnp.asarray(transition, jnp.float32),
            jnp.asarray(initial, jnp.float32),
        )
    )
    np.testing.assert_allclose(ours, theirs[:, :n_bins] + theirs[:, n_bins:], atol=1e-4)
    np.testing.assert_allclose(ours.sum(1), 1)


def _random_walk(n_bins: int, width: float = 1.5) -> np.ndarray:
    offset = np.abs(np.subtract.outer(np.arange(n_bins), np.arange(n_bins)))
    step = np.exp(-0.5 * (np.minimum(offset, n_bins - offset) / width) ** 2)
    block = step / step.sum(1, keepdims=True)
    return np.block([[0.98 * block, 0.02 * block], [0.02 * block, 0.98 * block]])


def test_leaving_out_a_misleading_band_helps():
    """Middle spikes and units follow the animal; bottom ones follow a wrong path."""
    rng = np.random.default_rng(4)
    n_bins, n_time = 40, 6000
    centers = 3.0 * np.arange(n_bins) + 1.5
    path = (np.arange(n_time) * 0.04) % 120.0
    true_bin = (path / 3).astype(int)
    wrong_bin = (true_bin + rng.integers(0, n_bins, n_time // 100).repeat(100)) % n_bins
    x = np.arange(n_bins)
    fields = 0.5 + 40 * np.exp(-0.5 * ((x[None] - rng.uniform(0, n_bins, (30, 1))) / 2.0) ** 2)
    depth = np.r_[np.full(15, 500.0), np.full(15, 1500.0)]
    counts = np.stack(
        [
            rng.poisson(f[np.where(d < 1000, wrong_bin, true_bin)] * BIN)
            for f, d in zip(fields, depth, strict=True)
        ]
    )
    evidence = np.zeros((12, n_time, n_bins), np.float32)
    middle = (counts[15:].T @ np.log(fields[15:])).astype(np.float32)
    bottom = (counts[:15].T @ np.log(fields[:15])).astype(np.float32)
    evidence[3 * 2 + 1] = middle  # 100-150 uV, 1.0-2.2 mm
    evidence[3 * 2 + 0] = bottom  # 100-150 uV, 0-1.0 mm
    result = information_by_depth(
        evidence,
        fields,
        counts,
        depth,
        _random_walk(n_bins),
        np.ones(2 * n_bins),
        centers,
        path,
        np.ones(n_time, bool),
        loop_length=120.0,
    )
    assert result["leave out bottom"]["median_cm"] < result["all"]["median_cm"]
    assert result["leave out bottom"]["median_cm"] == result["middle only"]["median_cm"]
    assert (
        result["sorted, leave out bottom"]["median_cm"] < result["sorted, bottom only"]["median_cm"]
    )
    assert result["sorted, middle only"] == result["sorted, leave out bottom"]


def test_map_agreement_by_depth_tells_stable_from_wandering_maps():
    rng = np.random.default_rng(5)
    t = np.arange(0, 200.0, 0.02)  # 20 laps of 10 s at 40 cm/s
    position = (t * 40.0) % 400.0
    speed = np.full(t.size, 40.0)
    lap = (t // 10).astype(int)

    def unit(centre_per_lap):
        centre = centre_per_lap[lap]
        distance = np.minimum(abs(position - centre), 400 - abs(position - centre))
        rate = 1 + 40 * np.exp(-0.5 * (distance / 20) ** 2)
        return np.sort(t[rng.random(t.size) < rate * 0.02] + 0.001)

    stable = unit(np.full(20, 200.0))
    wandering = unit(rng.uniform(0, 400, 20))
    rows = map_agreement_by_depth(
        t, position, speed, (100.0, 110.0), [stable, wandering], [1500.0, 300.0]
    )
    by_band = {(r["low_um"], r["high_um"]): r for r in rows}
    assert by_band[(1400.0, 1800.0)]["n_units"] == 1
    assert by_band[(1400.0, 1800.0)]["odd_even"] > 0.9
    assert by_band[(0.0, 600.0)]["odd_even"] < 0.6
    assert by_band[(600.0, 1000.0)]["n_units"] == 0


INFO_ROW = re.compile(r"^(\S.*?)\s+(-?\d\.\d{4}) \((\d\.\d{4})\) \|\s+(-?\d+\.\d) \|\s+(\d+)$")
# Cells whose GPU value sits within 0.0001 of a rounding boundary: the original computed the mark
# densities on a GPU in TensorFloat-32 (up to 0.03 nats from float64), the port in float64.
INFO_BOUNDARY_CELLS = {("sorted 60-80", "bits_per_spike"): 0.01005}


def parse_information_log(path) -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
    """Information table rows (bits/spike, SE, bits/s, spikes/s as printed) and the label shares."""
    text = path.read_text()
    table = {}
    for line in text.split("held-out identity information")[1].splitlines()[1:]:
        match = INFO_ROW.match(line)
        if not match:
            break
        table[match.group(1).strip()] = match.groups()[1:]
    shares = dict(
        zip(
            ("sorted", "chance"),
            re.search(
                r"sorted (\d\.\d{3}), matched by chance \(50 ms shift\) (\d\.\d{3})", text
            ).groups(),
            strict=True,
        )
    )
    shares["echo"] = re.search(r"sorted detection: (\d\.\d{3})", text).group(1)
    return table, shares


def assert_table_matches(table, printed, boundary_cells=None):
    boundary_cells = boundary_cells or {}
    assert set(table) == set(printed)
    for name, (mean, error, per_second, spikes) in table.items():
        boundary = boundary_cells.get((name, "bits_per_spike"))
        if boundary is None:
            assert f"{mean:.4f}" == printed[name][0], (name, mean)
        else:
            assert abs(mean - boundary) < 1e-4, (name, mean)
        assert f"{error:.4f}" == printed[name][1], (name, error)
        assert f"{per_second:.1f}" == printed[name][2], (name, per_second)
        assert f"{spikes:.0f}" == printed[name][3], (name, spikes)


def sorted_unit_spike_times() -> list[np.ndarray]:
    """Spike times of every sorted gio053 unit (``units_gio053.npz``), seconds."""
    units = np.load(PUBLIC / "decode" / "units_gio053.npz")
    times, stop = units["spike_times"], units["spike_times_index"].astype(int)
    return np.split(times, stop[:-1])


@pytest.fixture(scope="module")
def gio053_labels(gio053_fold2) -> dict:
    """Sorted-unit labels of every detection in the window, as ``hash_info.py`` matches them."""
    span = gio053_fold2
    spikes = sorted_unit_spike_times()
    info = json.loads(
        (PUBLIC / "data" / "gio053_npI3_20190421_vr" / "unit_match_by_channel.json").read_text()
    )["units"]

    def label(shift_s):
        return match_to_sorted_units(
            span["time"],
            span["depth"],
            [spikes[r["unit"]] + r["trough_lag_samples"] / 30000 + shift_s for r in info],
            [r["peak_y_um"] for r in info],
            [r["unit"] for r in info],
            span["window"],
        )

    labels = label(0.0)
    echo = near_sorted_detection(span["time"], span["depth"], labels >= 0)
    return {"label": labels, "chance": label(0.05), "echo": echo}


@real_gio053
def test_reproduces_real_hash_info_logs(gio053_fold2, gio053_labels, gio053_l10_fold2):
    """``hash_info.py 2 1280 shank`` (the about 20% hash share) and ``hash_info.py 2 640 l10``.

    Labels, echoes and occupancy are recomputed from the recording. The 1280-Gaussian fit's per-spike
    bits are the stored ones (its marks' densities are not recomputed here); the 10 cm prior fit's
    bits are recomputed from the stored fit.
    """
    span, labels = gio053_fold2, gio053_labels
    held = span["is_held"]
    t = span["time"][held]
    running_seconds = span["running"].sum() / 500
    running = span["running"][span["held_bin"]]
    label, echo = labels["label"], labels["echo"]

    stored_1280 = np.load(GIO053_SHANK / "hash_shank_f2_K1280.npz")
    np.testing.assert_array_equal(label, stored_1280["lab"])
    np.testing.assert_array_equal(echo, stored_1280["echo"])
    np.testing.assert_array_equal(held, stored_1280["held"])
    np.testing.assert_array_equal(running, stored_1280["ok"])
    np.testing.assert_array_equal(span["held_amplitude"], stored_1280["amp"][held])

    printed, shares = parse_information_log(GIO053_SHANK / "hash_info_2_1280.log")
    assert f"{(label >= 0).mean():.3f}" == shares["sorted"]
    assert f"{(labels['chance'] >= 0).mean():.3f}" == shares["chance"]
    assert f"{echo[label < 0].mean():.3f}" == shares["echo"]
    args = (label[held] >= 0, echo[held], span["held_amplitude"], running, t, running_seconds)
    assert_table_matches(information_table(stored_1280["bits"], *args), printed)
    share = hash_information_share(
        stored_1280["bits"], label[held] >= 0, running, t, running_seconds
    )
    assert (
        f"{share['hash_share']:.2f}"
        == f"{float(printed['hash'][2]) / float(printed['all'][2]):.2f}"
    )

    stored_l10 = np.load(GIO053_SHANK / "hash_l10_f2_K640.npz")
    occupancy = training_occupancy(
        span["position_time"],
        span["position"],
        span["speed"],
        (span["held"][0], span["held"][-1]),
        span["place_bin_centers"],
    )
    np.testing.assert_array_equal(occupancy, stored_l10["occ"])
    fit = gio053_l10_fold2
    bits = np.zeros(held.sum())
    bits[fit["running_spike"]] = spike_information_bits(
        fit["log_intensity"],
        total_rate(fit["log_rate_maps"]),
        span["bin_position"][span["held_bin"][fit["running_spike"]]],
        occupancy,
    )
    printed, _ = parse_information_log(GIO053_SHANK / "hash_info_2_640_l10.log")
    assert_table_matches(information_table(bits, *args), printed, INFO_BOUNDARY_CELLS)


DECODE_ROW = re.compile(r"^(\S.*?)\s+median\s+(\d+\.\d) <20cm (\d\.\d\d) >30cm (\d\.\d\d)$")
MAP_ROW = re.compile(r"^ (\d\.\d)-(\d\.\d) mm\s+(\d+) \| (\S+) \| (\S+) \| (\S+) \| (\S+)$")
DEPTH_NAMES = {
    "leave out 0-1.0 mm": "leave out bottom",
    "1.0-2.2 mm only": "middle only",
    "leave out 0-1.0 mm, x0.25": "leave out bottom, x0.25",
    "100+ uV, leave out 0-1.0 mm": "100+ uV, leave out bottom",
    "0-1.0 mm at weight 0.1": "bottom at weight 0.1",
    "sorted, leave out 0-1.0 mm": "sorted, leave out bottom",
    "sorted, 0-1.0 mm only": "sorted, bottom only",
    "sorted, 1.0-2.2 mm only": "sorted, middle only",
}


@real_gio053
def test_reproduces_real_depth_test_log(gio053_fold2):
    """``depth_test.py 2`` on the evidence ``dissect.py`` saved from the 1280-Gaussian fold-2 fit.

    The per-bin spike counts of the twelve groups are recomputed from the recording; the decodes
    use the saved evidence, sorted units' fields and counts, transitions and initial conditions.
    """
    span = gio053_fold2
    saved = np.load(GIO053_SHANK / "dissect_f2_K1280.npz")
    np.testing.assert_array_equal(saved["time"], span["centers"])
    group = amplitude_depth_groups(span["held_amplitude"], span["depth"][span["is_held"]])
    _, count = group_evidence(
        np.zeros((len(group), 1)), span["held_bin"], group, 12, len(span["centers"])
    )
    np.testing.assert_array_equal(count, saved["Ng"])

    info = json.loads(
        (PUBLIC / "data" / "gio053_npI3_20190421_vr" / "unit_match_by_channel.json").read_text()
    )["units"]
    unit_depth = np.array([r["peak_y_um"] for r in info])
    decodes = information_by_depth(
        saved["ident"],
        saved["unit_fields"],
        saved["unit_counts"],
        unit_depth,
        saved["T"],
        saved["pi"] / saved["pi"].sum(),
        saved["xb"],
        saved["animal"],
        saved["scored"],
        loop_length=400.0,
    )
    spikes = sorted_unit_spike_times()
    maps = map_agreement_by_depth(
        span["position_time"],
        span["position"],
        span["speed"],
        (saved["time"][0], saved["time"][-1]),
        [spikes[r["unit"]] for r in info],
        unit_depth,
    )

    lines = (GIO053_SHANK / "depth_test_2.log").read_text().splitlines()
    printed = {}
    for line in lines:
        match = DECODE_ROW.match(line)
        if match:
            printed[DEPTH_NAMES.get(match.group(1), match.group(1))] = match.groups()[1:]
    assert set(printed) == set(decodes)
    for name, (median, within, beyond) in printed.items():
        e = decodes[name]
        assert (f"{e['median_cm']:.1f}", f"{e['within_20cm']:.2f}", f"{e['beyond_30cm']:.2f}") == (
            median,
            within,
            beyond,
        ), name
    printed_maps = [MAP_ROW.match(line).groups() for line in lines if MAP_ROW.match(line)]
    assert len(printed_maps) == len(maps) == 6
    for row, values in zip(maps, printed_maps, strict=True):
        assert (
            f"{row['low_um'] / 1000:.1f}",
            f"{row['high_um'] / 1000:.1f}",
            f"{row['n_units']}",
            f"{row['odd_even']:.2f}",
            f"{row['first_second_half']:.2f}",
            f"{row['lap_rate_cv']:.2f}",
            f"{row['bits_per_spike']:.3f}",
        ) == values
