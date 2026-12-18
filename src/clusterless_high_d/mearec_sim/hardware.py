"""Neuropixels 1.0 acquisition applied to simulated voltage: ADC sampling offsets and 10-bit counts.

The simulated voltage is what the probe would have recorded before any correction, so the real extraction's
preprocessing (``raw_nwb.filter_and_reference``: band-pass, then the SpikeInterface ``phase_shift`` correction)
recovers the un-delayed signal. The NP1.0 offsets come from ``raw_nwb.np1_sample_shifts`` (one source for the
simulation and the extraction); it and the FFT shift import SpikeInterface lazily.
"""

from __future__ import annotations

import sys

import numpy as np
from numpy.typing import ArrayLike, NDArray

from clusterless_high_d.mearec_sim.population import EXTRACT_DIR

COUNT_RANGE = (-512, 511)  # NP1.0 AP data are 10-bit
PAD_S = 0.01  # reflected padding at each end of a block before the FFT shift


def np1_sample_shifts() -> NDArray[np.float64]:
    """Sampling offset of each of the 384 hardware channels in samples (0 to 11/13), as the extraction uses."""
    if str(EXTRACT_DIR) not in sys.path:
        sys.path.append(str(EXTRACT_DIR))
    from raw_nwb import np1_sample_shifts as shifts

    return np.asarray(shifts(384), float)


def apply_np1_adc_delays(traces: ArrayLike, fs: float) -> NDArray[np.float64]:
    """Resample each channel at its NP1.0 ADC sampling instant.

    The 12 channels sharing an NP1.0 ADC are converted in turn, so hardware channel k is sampled
    ``shift_k / fs`` later than the nominal sample time (``shift_k = raw_nwb.np1_sample_shifts()[k]``) and its
    recorded sample n holds the voltage at time ``(n + shift_k) / fs``: ``r_k[n] = v_k(n + shift_k)``. The
    extraction corrects with ``apply_fshift_sam(r, shift)``, which multiplies the spectrum by
    ``exp(-i omega shift)``, i.e. ``r_k[n - shift_k] = v_k(n)``. This applies the opposite phase,
    ``apply_fshift_sam(v, -shift)``, its exact inverse on the same periodic block apart from the Nyquist bin of
    an even-length block, which ``irfft`` keeps real. It is band-limited interpolation of the unfiltered trace,
    as the hardware samples the voltage before any filter.

    Edges: the FFT treats a block as periodic, so the block is padded by odd reflection (``2 x[0] - x[k]``,
    which keeps the slope continuous) with ``PAD_S`` seconds at each end, shifted, and the padding trimmed; the
    wrap-around step then lies ``PAD_S`` outside the data. The output's first and last ~``PAD_S`` rest on the
    reflection rather than on real voltage, so process a long recording in blocks carrying at least ``PAD_S``
    of real data on each side and trim it.

    Parameters
    ----------
    traces : ArrayLike, shape (n_time, 384)
        Voltage at the nominal sample times, uV, hardware channel order.
    fs : float
        Sampling rate, Hz (sets the padding length only; the offsets are in samples).

    Returns
    -------
    NDArray[np.float64], shape (n_time, 384)
        Voltage at each channel's sampling instant, uV.
    """
    from spikeinterface.preprocessing.phase_shift import apply_fshift_sam

    x = np.asarray(traces, float)
    shifts = np1_sample_shifts()
    if x.ndim != 2 or x.shape[1] != len(shifts):
        raise ValueError(f"traces shape {x.shape}: need (n_time, {len(shifts)}) in hardware order")
    pad = min(int(round(PAD_S * fs)), x.shape[0] - 1)
    padded = np.pad(x, ((pad, pad), (0, 0)), mode="reflect", reflect_type="odd")
    return apply_fshift_sam(padded, -shifts, axis=0)[pad : pad + x.shape[0]]


def to_counts(traces_uv: ArrayLike, uv_per_count: float) -> tuple[NDArray[np.int16], int]:
    """Round voltage to NP1.0 10-bit ADC counts, clipping to ``COUNT_RANGE``.

    Parameters
    ----------
    traces_uv : ArrayLike, shape (n_time, n_channels)
        Voltage, uV.
    uv_per_count : float
        uV per count; take it from the real file (``raw_nwb.series_info(...)["uv_per_count"]``).

    Returns
    -------
    counts : NDArray[np.int16], shape (n_time, n_channels)
        Nearest count (ties to even), clipped to [-512, 511].
    n_clipped : int
        Number of samples whose nearest count was outside that range.
    """
    lo, hi = COUNT_RANGE
    c = np.rint(np.asarray(traces_uv, float) / uv_per_count)
    n_clipped = int(np.count_nonzero((c < lo) | (c > hi)))
    return np.clip(c, lo, hi).astype(np.int16), n_clipped
