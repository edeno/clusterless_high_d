"""Neuropixels 1.0 hardware applied to simulated voltage: ADC sampling offsets and 10-bit counts."""

import sys
from pathlib import Path

import numpy as np
import scipy.signal

from clusterless_high_d.mearec_sim.hardware import COUNT_RANGE, apply_np1_adc_delays, to_counts

EXTRACT = "/cumulus/edeno/lowocc/benchmark/public/extract"
REAL_NWB = Path(
    "/cumulus/edeno/lowocc/benchmark/public/dandi_000053/sub-npI3/"
    "sub-npI3_ses-20190421_behavior+ecephys.nwb"
)
FS = 30_000.0
N_CHANNELS = 384
INTERIOR_S = 0.5  # raw_nwb.MARGIN_S: the extraction's filter margin
RMS_BOUND_UV = 0.5


def _raw_nwb():
    if EXTRACT not in sys.path:
        sys.path.append(EXTRACT)
    import raw_nwb

    return raw_nwb


def _rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def test_adc_delay_is_the_sampling_offset():
    """A channel sampled shift_k / fs late records v((n + shift_k) / fs): checked on sinusoids, no FFT on our side."""
    shifts = _raw_nwb().np1_sample_shifts(N_CHANNELS)
    n = int(FS * 0.2)
    rng = np.random.default_rng(1)
    freq = rng.uniform(500.0, 6000.0, N_CHANNELS)
    phase = rng.uniform(0.0, 2 * np.pi, N_CHANNELS)

    def voltage(t):  # (n_time, n_channels) uV
        return 100.0 * np.sin(2 * np.pi * freq * t + phase)

    nominal = voltage(np.arange(n)[:, None] / FS)
    sampled_late = voltage((np.arange(n)[:, None] + shifts) / FS)
    interior = slice(int(0.02 * FS), n - int(0.02 * FS))

    got = apply_np1_adc_delays(nominal, FS)

    assert got.shape == nominal.shape
    assert np.max(np.abs(got - sampled_late)[interior]) < RMS_BOUND_UV
    sampled_early = voltage((np.arange(n)[:, None] - shifts) / FS)
    assert np.max(np.abs(got - sampled_early)[interior]) > 10 * RMS_BOUND_UV


def test_adc_delay_round_trip():
    """The extraction's phase-shift correction undoes the simulated ADC offsets; the wrong sign does not."""
    raw_nwb = _raw_nwb()
    from spikeinterface.preprocessing.phase_shift import apply_fshift_sam

    rng = np.random.default_rng(0)
    n = int(3.0 * FS)
    x = rng.normal(0.0, 10.0, (n, N_CHANNELS))
    t = np.arange(-30, 31) / FS
    spike = -150.0 * np.exp(-0.5 * (t / 2e-4) ** 2)  # ~0.5 ms trough
    for c, s in zip(rng.integers(0, N_CHANNELS, 200), rng.integers(100, n - 100, 200), strict=True):
        x[s - 30 : s + 31, c] += spike
    sos = raw_nwb.bandpass_sos([300.0, 6000.0], FS)
    shifts = raw_nwb.np1_sample_shifts(N_CHANNELS)
    expected = scipy.signal.sosfiltfilt(sos, x, axis=0)
    interior = slice(int(INTERIOR_S * FS), n - int(INTERIOR_S * FS))

    def corrected(recorded):
        return raw_nwb.filter_and_reference(recorded, 1.0, sos, None, shifts)[interior]

    err = _rms(corrected(apply_np1_adc_delays(x, FS)), expected[interior])
    err_wrong_sign = _rms(corrected(apply_fshift_sam(x, shifts, axis=0)), expected[interior])
    err_no_delay = _rms(corrected(x), expected[interior])

    print(
        f"rms error: {err:.4f} uV; wrong sign {err_wrong_sign:.2f} uV; no delay {err_no_delay:.2f} uV"
    )
    assert err < RMS_BOUND_UV
    assert err_wrong_sign > RMS_BOUND_UV
    assert err_no_delay > RMS_BOUND_UV


def test_counts_clip_and_round():
    uv_per_count = _raw_nwb().series_info(str(REAL_NWB), "acquisition/ElectricalSeries")[
        "uv_per_count"
    ]
    lo, hi = COUNT_RANGE
    assert (lo, hi) == (-512, 511)  # NP1.0 AP data are 10-bit
    rng = np.random.default_rng(2)
    x = rng.uniform(-700.0, 700.0, (5000, 8)) * uv_per_count
    x[0, :4] = (
        np.array([lo - 0.4, lo - 0.6, hi + 0.4, hi + 0.6]) * uv_per_count
    )  # rounds in, out, in, out

    counts, n_clipped = to_counts(x, uv_per_count)

    assert counts.dtype == np.int16 and counts.shape == x.shape
    assert counts.min() >= lo and counts.max() <= hi
    exact = x / uv_per_count
    outside = (exact < lo - 0.5) | (exact > hi + 0.5)
    assert n_clipped == int(outside.sum())
    assert counts[0, :4].tolist() == [lo, lo, hi, hi]
    assert np.all(counts[outside & (exact < 0)] == lo) and np.all(
        counts[outside & (exact > 0)] == hi
    )
    assert np.max(np.abs(counts[~outside] * uv_per_count - x[~outside])) <= uv_per_count / 2 + 1e-9
