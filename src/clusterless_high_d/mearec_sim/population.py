"""Unit targets from a real recording's sorted units, and their match to library templates.

Imports only NumPy, SciPy and this package's probe module so the generation environment (MEArec, no JAX)
can use it. ``simulation`` is imported for the loop helpers it shares with the decoding-side simulator.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from clusterless_high_d.mearec_sim.probe import np1_hardware_locations
from clusterless_high_d.simulation import GRID_CM, _tuning_information, loop_bins

EXTRACT_DIR = Path("/cumulus/edeno/lowocc/benchmark/public/extract")
BAND_HZ = (300.0, 6000.0)  # the extraction's band-pass
LOOP_LENGTH_CM = 400.0
RUN_SPEED_CM_S = 4.0
Y_RANGE_UM = (0.0, 3200.0)  # depth of the in-brain contacts, as ``probe.in_brain_channels``


@dataclass(frozen=True)
class UnitTarget:
    """What a simulated unit should look like on the probe.

    ``peak_y_um`` is the hardware depth of its peak contact, ``amp_uv`` its peak amplitude (positive, minus the
    most negative value of the band-passed average), ``rate_hz`` its mean rate while running and
    ``information_bits`` its cross-validated spatial information per spike.
    """

    unit_id: int
    kind: Literal["sorted", "unsorted"]
    peak_y_um: float
    amp_uv: float
    rate_hz: float
    information_bits: float


@dataclass(frozen=True)
class Match:
    """A library template, moved ``shift_rows`` steps along the shank and scaled by ``scale``.

    ``achieved_*`` are what the moved, scaled template gives; ``within_limits`` says both are inside the
    tolerances, otherwise this is the nearest template and the unit is to be counted as unmatched.
    """

    template_index: int
    shift_rows: int
    scale: float
    achieved_y_um: float
    achieved_amp_uv: float
    within_limits: bool


def sorted_unit_targets(
    unit_match_json: Path,
    unit_spike_times: Mapping[int, NDArray],
    position_time: NDArray,
    position_cm: NDArray,
    *,
    speed_cm_s: NDArray,
    y_range_um: tuple[float, float],
    window_s: tuple[float, float] = (0.0, 727.1),
    length_cm: float = LOOP_LENGTH_CM,
) -> list[UnitTarget]:
    """Targets for the sorted units whose peak contact lies in ``y_range_um``.

    Depth and amplitude are the file's ``peak_y_um`` and ``avg_amp_uv``. Running rate and cross-validated
    spatial information are computed as ``simulation.simulate_session`` does, with the position samples as the
    time bins.

    Parameters
    ----------
    unit_match_json : Path
        ``unit_match_by_channel.json``. Its ``unit`` is the row of the NWB units table.
    unit_spike_times : Mapping[int, NDArray]
        Sorted spike times (s, the position's clock) by that row; must hold every unit in range.
    position_time : NDArray, shape (n_time,)
        Regular position sample times, s.
    position_cm : NDArray, shape (n_time,)
        Position around the loop, cm.
    speed_cm_s : NDArray, shape (n_time,)
    y_range_um : tuple of float
        Keep units with ``y_range_um[0] <= peak_y_um <= y_range_um[1]``.
    window_s : tuple of float
        Spikes and position outside are ignored.
    length_cm : float
        Loop length.

    Returns
    -------
    list of UnitTarget
        One per unit in range, in the file's order.
    """
    rows = json.loads(Path(unit_match_json).read_text())["units"]
    in_window = (position_time >= window_s[0]) & (position_time <= window_s[1])
    time, position, speed = position_time[in_window], position_cm[in_window], speed_cm_s[in_window]
    step = (time[-1] - time[0]) / (time.size - 1)
    position_bin, lap, running = loop_bins(position, speed, length_cm, RUN_SPEED_CM_S)
    n_bins = int(round(length_cm / GRID_CM))
    targets = []
    for row in rows:
        if not y_range_um[0] <= row["peak_y_um"] <= y_range_um[1]:
            continue
        spikes = np.asarray(unit_spike_times[row["unit"]], dtype=float)
        spikes = spikes[(spikes >= window_s[0]) & (spikes <= window_s[1])]
        spike_bin = np.clip(np.round((spikes - time[0]) / step).astype(int), 0, time.size - 1)
        in_run = spike_bin[running[spike_bin]]
        if in_run.size:
            rate = in_run.size / (running.sum() * step)
            information = _tuning_information(in_run, position_bin, lap, running, n_bins)
        else:
            rate, information = 0.0, 0.0
        targets.append(
            UnitTarget(
                int(row["unit"]),
                "sorted",
                float(row["peak_y_um"]),
                float(row["avg_amp_uv"]),
                float(rate),
                float(information),
            )
        )
    return targets


def library_peak_amp_and_y(
    templates: NDArray, fs: float, band_hz: tuple[float, float] = BAND_HZ
) -> tuple[NDArray, NDArray]:
    """Peak amplitude and depth of each library template as the extraction would see its unit.

    Each template is band-passed with the extraction's zero-phase filter (``raw_nwb.bandpass_sos``); its peak is
    the most negative value over contacts and time. No median reference is applied.

    Parameters
    ----------
    templates : NDArray, shape (n_templates, 384, n_samples)
        Template voltage, uV, channels in hardware order.
    fs : float
        Template sampling rate, Hz.

    Returns
    -------
    peak_amp_uv : NDArray, shape (n_templates,)
        Minus the most negative value (positive).
    peak_y_um : NDArray, shape (n_templates,)
        Hardware y of that contact.
    """
    import scipy.signal

    if str(EXTRACT_DIR) not in sys.path:
        sys.path.append(str(EXTRACT_DIR))
    from raw_nwb import bandpass_sos

    filtered = scipy.signal.sosfiltfilt(bandpass_sos(list(band_hz), fs), templates, axis=-1)
    per_channel = filtered.min(axis=-1)  # (n_templates, 384)
    peak_channel = per_channel.argmin(axis=-1)
    amp = -per_channel[np.arange(len(templates)), peak_channel]
    return amp, np1_hardware_locations()[peak_channel, 1]


def template_footprint_y_um(templates: NDArray, fraction: float = 0.1) -> NDArray[np.float64]:
    """Lowest and highest hardware y carrying at least ``fraction`` of each template's peak deflection.

    Returns
    -------
    NDArray, shape (n_templates, 2)
    """
    deflection = np.abs(templates).max(axis=-1)  # (n_templates, 384)
    y = np1_hardware_locations()[:, 1]
    out = np.empty((len(templates), 2))
    for i, d in enumerate(deflection):
        on = y[d >= fraction * d.max()]
        out[i] = on.min(), on.max()
    return out


def match_templates(
    peak_y_um: NDArray,
    peak_amp_uv: NDArray,
    targets: list[UnitTarget],
    *,
    depth_tol_um: float = 20.0,
    amp_tol: float = 0.10,
    scale_range: tuple[float, float] = (0.5, 2.0),
    shift_step_um: float = 40.0,
    footprint_y_um: NDArray | None = None,
    y_range_um: tuple[float, float] = Y_RANGE_UM,
) -> list[Match]:
    """Match each target to a library template, a shift along the shank and an amplitude scale.

    A template moves only in whole multiples of ``shift_step_um`` (``shift_rows``, positive towards larger y),
    which keeps the probe's contact stagger, and only while its footprint stays inside ``y_range_um``. The scale
    is the amplitude ratio clipped to ``scale_range``. A match is within limits when the achieved depth is within
    ``depth_tol_um`` and the achieved amplitude within the fraction ``amp_tol`` of the target. Among matches
    within limits the one needing the smallest change (``|log2 scale| + |shift_rows| / 4``) wins; a target with
    none keeps the candidate with the smallest combined normalised error and ``within_limits=False``.

    Parameters
    ----------
    peak_y_um, peak_amp_uv : NDArray, shape (n_templates,)
        Library depth and amplitude, as ``library_peak_amp_and_y`` returns them.
    targets : list of UnitTarget
    footprint_y_um : NDArray, shape (n_templates, 2), optional
        Lowest and highest y of each template's footprint; ``template_footprint_y_um``. Default the peak contact.
    y_range_um : tuple of float
        Depth range of the contacts to keep the footprint inside.

    Returns
    -------
    list of Match
        One per target, in order; none is dropped.
    """
    peak_y = np.asarray(peak_y_um, dtype=float)
    peak_amp = np.asarray(peak_amp_uv, dtype=float)
    footprint = np.column_stack([peak_y, peak_y]) if footprint_y_um is None else footprint_y_um
    k_lo = np.ceil((y_range_um[0] - footprint[:, 0]) / shift_step_um - 1e-9).astype(int)
    k_hi = np.floor((y_range_um[1] - footprint[:, 1]) / shift_step_um + 1e-9).astype(int)
    k_max = int(np.ceil((y_range_um[1] - y_range_um[0]) / shift_step_um)) + 1
    shifts = np.arange(-k_max, k_max + 1)  # (n_shifts,)
    allowed = (shifts[None] >= k_lo[:, None]) & (shifts[None] <= k_hi[:, None])
    if not allowed.any(axis=1).all():
        raise ValueError("a template's footprint does not fit inside y_range_um at any shift")
    achieved_y = peak_y[:, None] + shifts[None] * shift_step_um  # (n_templates, n_shifts)
    matches = []
    for t in targets:
        scale = np.clip(t.amp_uv / peak_amp, *scale_range)  # (n_templates,)
        depth_err = np.abs(achieved_y - t.peak_y_um)
        amp_err = np.abs(scale * peak_amp - t.amp_uv) / t.amp_uv
        ok = allowed & (depth_err <= depth_tol_um + 1e-9) & (amp_err[:, None] <= amp_tol + 1e-9)
        if ok.any():
            change = np.abs(np.log2(scale))[:, None] + np.abs(shifts)[None] / 4
            cost = np.where(ok, change, np.inf)
        else:
            cost = np.where(allowed, depth_err / depth_tol_um + amp_err[:, None] / amp_tol, np.inf)
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        matches.append(
            Match(
                int(i),
                int(shifts[j]),
                float(scale[i]),
                float(achieved_y[i, j]),
                float(scale[i] * peak_amp[i]),
                bool(ok[i, j]),
            )
        )
    return matches
