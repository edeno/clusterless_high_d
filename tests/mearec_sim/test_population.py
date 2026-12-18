"""Unit targets from the real sorted units, and matching them to library templates."""

import json
from pathlib import Path

import numpy as np
import pytest

from clusterless_high_d.mearec_sim.population import (
    Match,
    UnitTarget,
    library_peak_amp_and_y,
    match_templates,
    sorted_unit_targets,
    template_footprint_y_um,
)
from clusterless_high_d.mearec_sim.probe import np1_hardware_locations

DATA = Path("/cumulus/edeno/lowocc/benchmark/public/data/gio053_npI3_20190421_vr")
NWB = Path(
    "/cumulus/edeno/lowocc/benchmark/public/dandi_000053/sub-npI3/"
    "sub-npI3_ses-20190421_behavior+ecephys.nwb"
)
SMOKE = Path("/cumulus/edeno/lowocc/benchmark/public/sim_mearec/templates/smoke/templates.h5")
RAW_NWB = Path("/cumulus/edeno/lowocc/benchmark/public/extract/raw_nwb.py")
Y_RANGE = (1000.0, 1640.0)


def target(y, amp, unit_id=0):
    return UnitTarget(unit_id, "sorted", y, amp, 5.0, 0.5)


def test_match_exact_template_needs_no_change():
    (m,) = match_templates(np.array([1200.0]), np.array([100.0]), [target(1200.0, 100.0)])
    assert (m.template_index, m.shift_rows, m.scale) == (0, 0, 1.0)
    assert m.achieved_y_um == 1200.0 and m.achieved_amp_uv == 100.0 and m.within_limits


def test_match_uses_shift_and_scale_within_limits():
    (m,) = match_templates(np.array([1200.0]), np.array([100.0]), [target(1280.0, 150.0)])
    assert (m.template_index, m.shift_rows) == (0, 2)
    assert m.scale == pytest.approx(1.5)
    assert m.achieved_y_um == 1280.0 and m.within_limits


def test_match_picks_the_template_needing_least_change():
    peak_y, peak_amp = np.array([1000.0, 1300.0]), np.array([60.0, 110.0])
    (m,) = match_templates(peak_y, peak_amp, [target(1300.0, 100.0)])
    assert (m.template_index, m.shift_rows) == (1, 0)
    assert m.scale == pytest.approx(100 / 110)


def test_unmatchable_unit_is_kept():
    (m,) = match_templates(np.array([1200.0]), np.array([100.0]), [target(1200.0, 300.0)])
    assert isinstance(m, Match) and not m.within_limits
    assert m.template_index == 0 and m.scale == 2.0  # nearest, at the edge of the scale range


def test_shift_is_a_multiple_of_the_step_and_depth_off_by_more_than_tol_is_flagged():
    (m,) = match_templates(np.array([1200.0]), np.array([100.0]), [target(1220.0, 100.0)])
    assert m.shift_rows in (0, 1) and m.within_limits  # 20 um is half a step
    (m,) = match_templates(np.array([1200.0]), np.array([100.0]), [target(1230.0, 100.0)])
    assert m.shift_rows == 1 and m.achieved_y_um == 1240.0 and m.within_limits
    (m,) = match_templates(
        np.array([1200.0]), np.array([100.0]), [target(1230.0, 100.0)], shift_step_um=100.0
    )
    assert m.achieved_y_um == 1200.0 and not m.within_limits


def test_shift_keeps_the_footprint_on_in_brain_contacts():
    footprint = np.array([[1100.0, 1300.0]])
    (m,) = match_templates(
        np.array([1200.0]),
        np.array([100.0]),
        [target(3200.0, 100.0)],
        footprint_y_um=footprint,
        y_range_um=(0.0, 3200.0),
    )
    assert 1300.0 + m.shift_rows * 40.0 <= 3200.0
    assert m.shift_rows == 47 and not m.within_limits  # 1200 + 47 * 40 = 3080, 120 um short


def test_every_target_gets_a_match_in_order():
    targets = [target(1000.0 + 50 * i, 80.0 + 5 * i, unit_id=i) for i in range(6)]
    matches = match_templates(np.array([1100.0, 1250.0]), np.array([90.0, 100.0]), targets)
    assert len(matches) == len(targets)


def test_template_footprint_and_peak_of_a_synthetic_template():
    n_samples = 224
    template = np.zeros((1, 384, n_samples))
    t = np.arange(n_samples)
    pulse = -np.exp(-0.5 * ((t - 100) / 3.0) ** 2) + 0.4 * np.exp(-0.5 * ((t - 112) / 6.0) ** 2)
    template[0, 100] = 80 * pulse
    template[0, 104] = 30 * pulse  # 40 um up
    footprint = template_footprint_y_um(template, fraction=0.1)
    hardware_y = np1_hardware_locations()[:, 1]
    assert footprint.shape == (1, 2)
    assert footprint[0, 0] == hardware_y[100] and footprint[0, 1] == hardware_y[104]
    if not RAW_NWB.exists():
        pytest.skip("extraction code not on this machine")
    amp, y = library_peak_amp_and_y(template, fs=32000.0)
    assert y[0] == hardware_y[100]
    assert 0.7 * 80 < amp[0] <= 80  # band-pass takes some of the pulse


def test_sorted_unit_targets_rate_and_information(tmp_path):
    rng = np.random.default_rng(0)
    time = np.arange(0, 600, 0.02)
    position = (time * 20.0) % 400.0  # 20 cm/s, 30 laps
    speed = np.full(time.size, 20.0)
    on_field = (position > 100) & (position < 140)
    spikes = {}
    for unit, probability in ((0, 0.0), (1, 0.01)):  # flat vs place-tuned: spikes per bin
        p = np.where(on_field, 0.02, 0.0) if unit == 0 else np.full(time.size, probability)
        spikes[unit] = time[rng.random(time.size) < p] + 0.001
    units = [
        {"unit": u, "peak_y_um": 1200.0 + 100 * u, "avg_amp_uv": 90.0 + 10 * u} for u in (0, 1)
    ]
    units.append({"unit": 2, "peak_y_um": 2500.0, "avg_amp_uv": 70.0})  # out of range
    spikes[2] = spikes[1]
    path = tmp_path / "unit_match.json"
    path.write_text(json.dumps({"units": units}))
    out = sorted_unit_targets(
        path, spikes, time, position, speed_cm_s=speed, y_range_um=Y_RANGE, window_s=(0.0, 600.0)
    )
    assert [t.unit_id for t in out] == [0, 1]
    assert all(t.kind == "sorted" for t in out)
    assert [t.peak_y_um for t in out] == [1200.0, 1300.0]
    assert [t.amp_uv for t in out] == [90.0, 100.0]
    assert out[0].rate_hz == pytest.approx(len(spikes[0]) / 600.0, rel=0.02)
    assert out[1].rate_hz == pytest.approx(0.01 / 0.02, rel=0.1)
    assert out[0].information_bits > 1.0  # fires in 10% of the loop: ~3.3 bits at most
    assert out[1].information_bits < 0.1


@pytest.mark.skipif(not (DATA / "unit_match_by_channel.json").exists(), reason="no gio053 data")
def test_targets_from_real_units():
    h5py = pytest.importorskip("h5py")
    if not NWB.exists():
        pytest.skip("no NWB file")
    file = DATA / "unit_match_by_channel.json"
    rows = json.loads(file.read_text())["units"]
    in_range = [r for r in rows if Y_RANGE[0] <= r["peak_y_um"] <= Y_RANGE[1]]
    with h5py.File(NWB, "r") as f:
        spike_times, index = f["units/spike_times"][:], f["units/spike_times_index"][:]
    starts = np.r_[0, index[:-1]]
    spikes = {r["unit"]: spike_times[starts[r["unit"]] : index[r["unit"]]] for r in in_range}
    pos = np.load(DATA / "position.npz")
    targets = sorted_unit_targets(
        file,
        spikes,
        pos["time"],
        pos["xy"][:, 0],
        speed_cm_s=pos["speed"],
        y_range_um=Y_RANGE,
    )
    assert len(targets) == len(in_range) > 0
    for t, r in zip(targets, in_range, strict=True):
        assert (t.unit_id, t.kind) == (r["unit"], "sorted")
        assert t.peak_y_um == r["peak_y_um"] and t.amp_uv == r["avg_amp_uv"]
        assert np.isfinite([t.rate_hz, t.information_bits]).all()
        assert t.rate_hz >= 0 and t.information_bits >= 0


@pytest.mark.skipif(not SMOKE.exists() or not RAW_NWB.exists(), reason="no smoke library")
def test_library_peaks_sit_at_their_peak_contact():
    h5py = pytest.importorskip("h5py")
    with h5py.File(SMOKE, "r") as f:
        templates = f["templates"][:]
    amp, y = library_peak_amp_and_y(templates, fs=32000.0)
    assert amp.shape == y.shape == (templates.shape[0],)
    assert (amp > 0).all()
    ys = np1_hardware_locations()[:, 1]
    raw_peak = ys[np.abs(templates).max(axis=-1).argmax(axis=-1)]
    assert np.abs(y - raw_peak).max() <= 40.0
