"""The generation driver: derived templates, seeded MEArec runs, chunk edges, ADC delays by block, noise level.

The MEArec tests need the generation env and the template library (``conftest.TEMPLATE_LIBRARY``); see ``test_probe.py`` for
the command. With MEAREC_GEN_ENV=1 a missing module or library fails instead of skipping. Sizes are small: 1-2 s
recordings, and one 60 s recording for the spike-position clock check.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.signal
import yaml

from clusterless_high_d.mearec_sim.generate import (
    DelayedCounts,
    preprocessing_noise_gain,
    real_noise_sd_uv,
    shift_along_shank,
)
from clusterless_high_d.mearec_sim.population import Match
from clusterless_high_d.mearec_sim.probe import np1_hardware_locations

from .conftest import TEMPLATE_LIBRARY

EXTRACT = "/cumulus/edeno/lowocc/benchmark/public/extract"
DATA = Path("/cumulus/edeno/lowocc/benchmark/public/data/gio053_npI3_20190421_vr")
REAL_NWB = Path(
    "/cumulus/edeno/lowocc/benchmark/public/dandi_000053/sub-npI3/"
    "sub-npI3_ses-20190421_behavior+ecephys.nwb"
)
LIBRARY = TEMPLATE_LIBRARY
SERIES = "acquisition/ElectricalSeries"
POSITION = "processing/behavior/Position/position"
FS = 30_000.0
UV_PER_COUNT = 2.34375  # the real file's; test_hardware reads it from the file


def _raw_nwb():
    if EXTRACT not in sys.path:
        sys.path.append(EXTRACT)
    import raw_nwb

    return raw_nwb


@pytest.fixture(scope="module")
def mearec(require_module):
    module = require_module("MEArec")
    if not (LIBRARY / "templates.h5").exists():
        message = f"no template library at {LIBRARY}"
        if os.environ.get("MEAREC_GEN_ENV") == "1":
            pytest.fail(message)
        pytest.skip(message)
    return module


def _config(folder: Path, *, window_s, y_range_um, noise_level_uv=10.0, noise_seed=4) -> Path:
    config = {
        "session": "sim_test",
        "layer": "L0",
        "window_s": list(window_s),
        "y_range_um": list(y_range_um),
        "population": "sorted",
        "template_library": str(LIBRARY / "templates.h5"),
        "inputs": {
            "real_nwb": str(REAL_NWB),
            "unit_match": str(DATA / "unit_match_by_channel.json"),
            "position": str(DATA / "position.npz"),
            "extraction_work_dir": str(DATA / "work"),
        },
        "seeds": {
            "templates": 1,
            "spiketrains": 2,
            "convolution": 3,
            "noise": noise_seed,
            "ours": 5,
        },
        "noise": {"mode": "uncorrelated", "level_uv": noise_level_uv},
        "mearec": {"fs": FS, "n_jobs": 0},
        "output": {"folder": str(folder), "large_folder": str(folder / "large")},
    }
    path = folder / "config.yaml"
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def _data_digest(nwb: Path) -> str:
    h = hashlib.sha256()
    with h5py.File(nwb, "r") as f:
        h.update(f[SERIES]["data"][:].tobytes())
        h.update(f["units/spike_times"][:].tobytes())
        h.update(f["units/id"][:].tobytes())
    return h.hexdigest()


def test_shift_moves_a_template_by_whole_steps_keeping_the_stagger():
    locations = np1_hardware_locations()
    template = np.zeros((384, 5))
    template[150] = 1.0
    for steps in (-3, 0, 2):
        moved = shift_along_shank(template, steps)
        (channel,) = np.flatnonzero(moved.any(axis=1))
        assert locations[channel, 1] == locations[150, 1] + 40.0 * steps
        assert locations[channel, 0] == locations[150, 0]  # same column: the stagger is kept
    edge = np.zeros((384, 5))
    edge[382] = 1.0
    assert not shift_along_shank(edge, 1).any()  # moved off the probe, nothing wraps
    assert not shift_along_shank(template, 5)[:20].any()  # vacated contacts are zero


def test_chunked_adc_delays_match_the_whole_array():
    """The NWB reader's blocks, each delayed with its margin, equal delaying the whole array."""
    from clusterless_high_d.mearec_sim.hardware import apply_np1_adc_delays

    raw_nwb = _raw_nwb()
    rng = np.random.default_rng(0)
    n, block = int(3 * FS), int(0.5 * FS)
    x = rng.normal(0.0, 18.0, (n, 384))
    t = np.arange(-30, 31) / FS
    edge = 2 * block  # a block boundary
    x[edge - 15 : edge + 46, 100:110] += -200.0 * np.exp(-0.5 * (t / 2e-4) ** 2)[:, None]
    whole = apply_np1_adc_delays(x, FS)
    reader = DelayedCounts(x.astype(np.float32), FS, UV_PER_COUNT)
    chunked = np.concatenate([reader.delayed(a, min(a + block, n)) for a in range(0, n, block)])

    assert chunked.shape == whole.shape
    # The FFT shift is circular sinc interpolation: content near Nyquist leaks from beyond any finite margin,
    # so the blocks are not float-exact before the band-pass. In the extraction's band they must be far below
    # one ADC count.
    sos = raw_nwb.bandpass_sos([300.0, 6000.0], FS)
    interior = slice(int(raw_nwb.MARGIN_S * FS), n - int(raw_nwb.MARGIN_S * FS))
    error = np.abs(
        scipy.signal.sosfiltfilt(sos, chunked, axis=0)
        - scipy.signal.sosfiltfilt(sos, whole, axis=0)
    )[interior]
    print(
        f"band-passed block error: max {error.max():.4f} uV, rms {np.sqrt(np.mean(error**2)):.5f} uV"
    )
    assert error.max() < UV_PER_COUNT / 10
    spike = slice(edge - 20, edge + 50)
    assert np.abs(chunked[spike, 100:110] - whole[spike, 100:110]).max() < UV_PER_COUNT / 10

    counts = np.concatenate([reader(a, min(a + block, n)) for a in range(0, n, block)])
    assert counts.dtype == np.int16 and counts.shape == (n, 384)
    np.testing.assert_array_equal(counts, np.rint(chunked / UV_PER_COUNT).clip(-512, 511))
    assert reader.n_clipped == 0


def test_noise_gain_matches_the_band_pass_and_reference():
    """White noise through the extraction's chain: the gain without a reference is the filter's power gain."""
    raw_nwb = _raw_nwb()
    sos = raw_nwb.bandpass_sos([300.0, 6000.0], FS)
    _, h = scipy.signal.sosfreqz(sos, worN=1 << 16, fs=FS)
    expected = np.sqrt(
        np.mean(np.abs(h) ** 4)
    )  # sosfiltfilt applies |H|^2; white noise is flat to Nyquist
    rng = np.random.default_rng(1)
    no_reference = preprocessing_noise_gain(
        20.0, FS, UV_PER_COUNT, (1000.0, 1640.0), seconds=4.0, rng=rng, reference=False
    )
    referenced = preprocessing_noise_gain(
        20.0, FS, UV_PER_COUNT, (1000.0, 1640.0), seconds=4.0, rng=rng
    )
    print(
        f"gain: analytic {expected:.4f}, chain {no_reference:.4f}, with median reference {referenced:.4f}"
    )
    assert no_reference == pytest.approx(expected, rel=0.01)
    assert referenced == pytest.approx(no_reference, rel=0.05)


def test_derived_templates_measure_as_matched(mearec, tmp_path):
    from clusterless_high_d.mearec_sim.generate import derive_templates
    from clusterless_high_d.mearec_sim.population import library_peak_amp_and_y

    library = mearec.load_templates(LIBRARY / "templates.h5", verbose=False)
    fs = 1000.0 / library.info["params"]["dt"]
    amp, y = library_peak_amp_and_y(np.asarray(library.templates), fs)
    matches = [
        Match(0, 2, 1.5, y[0] + 80.0, 1.5 * amp[0], True),
        Match(3, -1, 0.7, y[3] - 40.0, 0.7 * amp[3], True),
    ]
    derived = mearec.load_templates(
        derive_templates(LIBRARY / "templates.h5", matches, tmp_path / "derived.h5"), verbose=False
    )
    got_amp, got_y = library_peak_amp_and_y(np.asarray(derived.templates), fs)
    np.testing.assert_allclose(got_y, [m.achieved_y_um for m in matches])
    np.testing.assert_allclose(got_amp, [m.achieved_amp_uv for m in matches], rtol=1e-5)
    np.testing.assert_allclose(
        derived.locations[:, 1], library.locations[[0, 3], 1] + np.array([80.0, -40.0])
    )


def _render(templates, spikes, duration_s, folder, noise_level_uv=0.0):
    from clusterless_high_d.mearec_sim.generate import simulate_voltage

    seeds = {"templates": 1, "spiketrains": 2, "convolution": 3, "noise": 4, "ours": 5}
    return simulate_voltage(
        templates,
        spikes,
        duration_s,
        fs=FS,
        noise_mode="uncorrelated",
        noise_level_uv=noise_level_uv,
        seeds=seeds,
        tmp_folder=folder,
    )


def test_one_chunk_keeps_the_sub_sample_jitter(mearec, tmp_path):
    """MEArec renders in one chunk with its jitter copies, so a unit's spikes are not one repeated waveform."""
    from clusterless_high_d.mearec_sim.generate import derive_templates

    templates = derive_templates(
        LIBRARY / "templates.h5", [Match(4, 0, 1.0, 0.0, 0.0, True)], tmp_path / "derived.h5"
    )
    times = 0.05 + 0.03 * np.arange(30)
    recgen = _render(templates, [times], 1.0, tmp_path / "tmp")
    assert recgen.info["templates"]["n_jitters"] == 10  # MEArec's default
    assert recgen.info["recordings"]["chunk_duration"] == 1.0  # the whole recording
    v = np.array(recgen.recordings, dtype=np.float64)
    channel = int(np.argmax(np.abs(v).max(axis=0)))
    snippets = np.stack([v[int(t * FS) - 20 : int(t * FS) + 40, channel] for t in times])
    trough = np.abs(snippets.min())
    spread = np.ptp(snippets, axis=0).max() / trough
    print(f"largest spike-to-spike difference: {spread:.3f} of the trough")
    assert spread > 0.05  # copies differ by ~15% of the trough on the flanks; one copy would give 0


def test_spike_across_chunk_edge(mearec, tmp_path):
    """Spikes 0.5 ms before a write-buffer boundary keep their full template through the blocked ADC delays.

    MEArec renders one chunk, so the chunk edges left are ``DelayedCounts``': its 1 s blocks must equal the delays
    applied to the whole recording at the spike and, after the extraction's band-pass, everywhere.
    """
    from clusterless_high_d.mearec_sim.generate import derive_templates
    from clusterless_high_d.mearec_sim.hardware import apply_np1_adc_delays

    raw_nwb = _raw_nwb()
    matches = [Match(i, 0, 1.0, 0.0, 0.0, True) for i in (0, 9, 18)]
    templates = derive_templates(LIBRARY / "templates.h5", matches, tmp_path / "derived.h5")
    recgen = _render(templates, [np.array([1.0 - 0.0005]) for _ in matches], 3.0, tmp_path / "tmp")
    voltage = np.array(recgen.recordings, dtype=np.float32)
    whole = apply_np1_adc_delays(voltage, FS)
    reader = DelayedCounts(voltage, FS, UV_PER_COUNT)
    block = int(FS)
    blocked = np.concatenate([reader.delayed(a, a + block) for a in range(0, len(voltage), block)])

    boundary = block
    peak_channels = np.abs(whole).max(axis=0) > 0.1 * np.abs(whole).max()
    assert (
        np.abs(blocked[boundary - 60 : boundary, peak_channels]).max() > 20.0
    )  # trough before the edge
    assert (
        np.abs(blocked[boundary : boundary + 90, peak_channels]).max() > 5.0
    )  # repolarisation after it
    spike = np.abs(blocked - whole)[boundary - 100 : boundary + 200].max()
    sos = raw_nwb.bandpass_sos([300.0, 6000.0], FS)
    interior = slice(int(raw_nwb.MARGIN_S * FS), len(voltage) - int(raw_nwb.MARGIN_S * FS))
    filtered = np.abs(
        scipy.signal.sosfiltfilt(sos, blocked, axis=0)
        - scipy.signal.sosfiltfilt(sos, whole, axis=0)
    )[interior].max()
    print(f"blocked - whole: {spike:.4f} uV at the spike, {filtered:.4f} uV band-passed")
    assert spike < UV_PER_COUNT / 10 and filtered < UV_PER_COUNT / 10


def test_noise_target_is_the_extraction_noise_sd():
    """The target reproduces the extraction's own noise_sd_median60 of a stream, and covers the y range's channels."""
    work = DATA / "work"
    sg4 = json.loads((work / "sg4_det.json").read_text())
    block = real_noise_sd_uv(work, (960.0, 1280.0))  # exactly sort group 4's contacts
    assert block["median_sd_uv"] == pytest.approx(sg4["noise_sd_median60"], rel=1e-12)
    phase_a = real_noise_sd_uv(work, (1000.0, 1640.0))
    assert sorted(phase_a["per_channel_sd_uv"]) == list(range(100, 164))
    print(f"noise target at 1,000-1,640 um: {phase_a['median_sd_uv']:.3f} uV")


@pytest.fixture(scope="module")
def two_runs(mearec, tmp_path_factory):
    from clusterless_high_d.mearec_sim.generate import generate_session

    window, y_range = (0.0, 2.0), (1000.0, 1320.0)  # the animal runs throughout 0-2 s
    folder = tmp_path_factory.mktemp("same_seeds")
    # the tests run on working trees; the manifest records the changes
    first = generate_session(
        _config(folder / "a", window_s=window, y_range_um=y_range), allow_uncommitted=True
    )
    second = generate_session(
        _config(folder / "b", window_s=window, y_range_um=y_range), allow_uncommitted=True
    )
    other = generate_session(
        _config(folder / "c", window_s=window, y_range_um=y_range, noise_seed=40),
        allow_uncommitted=True,
    )
    return first, second, other


def test_same_seeds_same_recording(two_runs):
    first, second, other = two_runs
    assert first != second
    assert _data_digest(first) == _data_digest(second)
    assert _data_digest(first) != _data_digest(other)  # the digest sees a change of noise seed
    manifest = json.loads((first.parents[1] / "manifest.json").read_text())
    assert manifest["seeds"]["numpy_global"]["value"] == 5


def _lag_log_likelihood(
    t: np.ndarray,
    position_cm: np.ndarray,
    spike_times: list[np.ndarray],
    fields: np.ndarray,
    grid_cm: float,
    length_cm: float,
    max_lag: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pooled Poisson log likelihood of spike trains under their fields with position read ``k`` samples later.

    L(k) = sum over spikes of log f_u(x[s + k]) - sum over samples j of sum_u f_u(x[j + k]) dt, where s is a
    spike's nearest position sample (as the generator reads position) and both sums run over the spikes and
    samples with ``max_lag <= j < n - max_lag``, so every shifted sample exists. Position sampling must be regular,
    so a shift of k samples is a shift of k dt in time. Spikes truly at x(t) maximise L at k = 0; spikes written
    late by d seconds maximise it at k = -d / dt.

    Parameters
    ----------
    t : np.ndarray, shape (n_samples,)
    position_cm : np.ndarray, shape (n_samples,)
    spike_times : list of np.ndarray, one per unit, each shape (n_spikes,)
    fields : np.ndarray, shape (n_units, n_bins)
        Rate in Hz per ``grid_cm`` bin.
    grid_cm, length_cm : float
    max_lag : int
        Lags -max_lag..max_lag samples are scored.

    Returns
    -------
    lags : np.ndarray, shape (2 * max_lag + 1,), int
    log_likelihood : np.ndarray, shape (2 * max_lag + 1,)
    """
    from clusterless_high_d.simulation import loop_bins

    dt = np.median(np.diff(t))
    np.testing.assert_allclose(np.diff(t), dt, rtol=1e-6)
    position_bin = loop_bins(position_cm, np.zeros_like(position_cm), length_cm)[0]
    n = len(t)
    lags = np.arange(-max_lag, max_lag + 1)
    with np.errstate(divide="ignore"):
        log_fields = np.log(fields)
    total_rate = fields.sum(axis=0)[position_bin]  # (n_samples,)
    interior = np.arange(max_lag, n - max_lag)
    log_likelihood = np.array([-total_rate[interior + k].sum() * dt for k in lags])
    midpoints = (t[1:] + t[:-1]) / 2
    for log_field, times in zip(log_fields, spike_times, strict=True):
        sample = np.searchsorted(midpoints, times)
        sample = sample[(sample >= max_lag) & (sample < n - max_lag)]
        log_likelihood += log_field[position_bin[sample[None, :] + lags[:, None]]].sum(axis=1)
    return lags, log_likelihood


def test_spikes_and_position_share_one_clock(mearec, tmp_path):
    """The written spikes are most likely under their fields at the written position with no time shift.

    A window starting after 0 (session time 300-360 s, running 44% of the time) exercises re-timing both the
    spikes and the copied position to start at 0. The field sets the rate at every position, running or not, so
    the likelihood is scored over all time. Lags span +-2 s in steps of one 20 ms position sample. Spike-count
    noise scatters the maximum of a correctly timed 60 s session over a few samples (simulated under the null:
    SD 1.4 samples, at most 4 in 100 draws), so it must lie within 5 samples (0.1 s) of 0. The same scan with
    every spike written 0.2 s late must fail that bound and find -0.2 s, so the test sees offsets far below the
    seconds a place-field width hides.
    """
    from clusterless_high_d.mearec_sim.generate import generate_session

    window = (300.0, 360.0)
    nwb = generate_session(
        _config(tmp_path, window_s=window, y_range_um=(1000.0, 1640.0)), allow_uncommitted=True
    )
    fields = np.load(tmp_path / "fields.npz")
    with h5py.File(nwb, "r") as f:
        series = f[POSITION]
        t = series["timestamps"][:]
        position = series["data"][:] * series["data"].attrs["conversion"] * 100.0  # cm
        ids = f["units/id"][:]
        times, index = f["units/spike_times"][:], f["units/spike_times_index"][:]
    np.testing.assert_array_equal(ids, fields["unit_id"])
    real = np.load(DATA / "position.npz")
    first = np.flatnonzero(real["time"] >= window[0])[0]
    # the window's own position samples, re-timed so the window starts at 0
    np.testing.assert_allclose(
        t, real["time"][first : first + len(t)] - window[0], rtol=0, atol=1e-9
    )
    np.testing.assert_array_equal(position, real["xy"][first : first + len(t), 0])
    trains = np.split(times, index[:-1])
    dt = np.median(np.diff(t))
    max_lag = int(round(2.0 / dt))
    scan = {
        "fields": fields["fields"],
        "grid_cm": float(fields["grid_cm"]),
        "length_cm": float(fields["length_cm"]),
        "max_lag": max_lag,
    }

    lags, log_likelihood = _lag_log_likelihood(t, position, trains, **scan)
    best = lags[np.argmax(log_likelihood)]
    late, late_log_likelihood = _lag_log_likelihood(t, position, [s + 0.2 for s in trains], **scan)
    best_late = late[np.argmax(late_log_likelihood)]
    print(
        f"{len(times)} spikes; best lag {best * dt:+.2f} s; spikes written 0.2 s late: {best_late * dt:+.2f} s"
    )
    tolerance = 5  # samples
    assert abs(best) <= tolerance
    assert abs(best_late) > tolerance  # the bound catches a 0.2 s offset...
    assert abs(best_late - round(-0.2 / dt)) <= tolerance  # ...and the scan finds it, with its sign


def test_a_missing_mearec_stage_marker_is_recorded_as_null():
    """MEArec's printed stage markers time its stages; one missing must not lose the run's manifest."""
    from clusterless_high_d.mearec_sim.generate import extrapolate, mearec_stage_seconds

    started = {"templates": 2.0, "convolution": 5.0, "noise": 9.0}
    assert mearec_stage_seconds(started, 20.0) == {
        "setup": 2.0,
        "templates": 3.0,
        "convolution": 4.0,
        "noise": 11.0,
    }
    del started["convolution"]
    stages = mearec_stage_seconds(started, 20.0)
    assert stages == {"setup": 2.0, "templates": None, "convolution": None, "noise": 11.0}
    timings = {"mearec_stages_s": stages, "delay_and_write_s": 10.0, "noise_calibration_s": 1.0}
    out = extrapolate(timings, n_samples=30_000, n_units=2, n_units_full=4, fs=FS)
    assert out["gen_recordings_s"] is None
    assert out["delay_and_write_s"] == pytest.approx(10.0 * round(727.08 * FS) / 30_000)
