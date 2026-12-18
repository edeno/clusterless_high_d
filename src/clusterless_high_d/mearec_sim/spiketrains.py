"""Spike trains of simulated units from random place fields, continuous in time.

Each unit gets a field from :func:`clusterless_high_d.simulation.random_field`, whose mean
rate over running occupancy is the unit's running rate and whose information is its
cross-validated information. Spikes are an inhomogeneous Poisson process whose rate is the
field at the animal's nearest-sample position, drawn on a ``STEP_S`` grid with each spike
placed uniformly inside its step, so spike times are not tied to position samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from clusterless_high_d.mearec_sim.population import UnitTarget
from clusterless_high_d.simulation import GRID_CM, loop_bins, random_field, spatial_information

STEP_S = 0.001
N_FIELD_DRAWS = 50
INFORMATION_TOLERANCE = 0.05


@dataclass(frozen=True)
class PlaceFieldTrains:
    """Simulated trains with the fields that made them.

    Attributes
    ----------
    spike_times : list[NDArray], each shape (n_spikes,)
        Seconds, within ``[position_time[0], position_time[-1] + dt)``.
    fields : NDArray, shape (n_units, n_bins)
        Rate in Hz per ``GRID_CM`` bin.
    achieved_information_bits : NDArray, shape (n_units,)
        Bits per spike of each field on ``running_occupancy``, as the target is defined;
        below the target when no draw reached it.
    running_occupancy : NDArray, shape (n_bins,)
        Share of running time per position bin; sums to 1.
    """

    spike_times: list[NDArray[np.float64]]
    fields: NDArray[np.float64]
    achieved_information_bits: NDArray[np.float64]
    running_occupancy: NDArray[np.float64]


def draw_field(
    rng: np.random.Generator, occupancy: NDArray, mean_rate: float, information: float
) -> NDArray[np.float64]:
    """``random_field`` redrawn until its information is within 5% of the target.

    One draw can fall short when its bumps sit on rarely visited positions; the closest of
    ``N_FIELD_DRAWS`` draws is kept if none comes within ``INFORMATION_TOLERANCE``. A target of
    0 bits (a cross-validated information clipped at 0) gives the flat field.
    """
    best, best_error = None, np.inf
    for _ in range(N_FIELD_DRAWS):
        field = random_field(rng, occupancy, mean_rate, information)
        achieved = spatial_information(field, occupancy)
        error = abs(achieved / information - 1) if information > 0 else achieved
        if error < best_error:
            best, best_error = field, error
        if error <= INFORMATION_TOLERANCE:
            break
    return best


def apply_refractory(times: NDArray, refractory_s: float) -> NDArray:
    """Remove each spike that follows the last kept spike by less than ``refractory_s``."""
    if times.size == 0:
        return times
    keep = np.ones(times.size, bool)
    last = times[0]
    for i in range(1, times.size):
        if times[i] - last < refractory_s:
            keep[i] = False
        else:
            last = times[i]
    return times[keep]


def place_field_trains(
    targets: list[UnitTarget],
    position_cm: NDArray,
    position_time: NDArray,
    *,
    speed_cm_s: NDArray,
    length_cm: float,
    rng: np.random.Generator,
    gain: NDArray | None = None,
    refractory_s: float = 0.002,
    run_speed_cm_s: float = 4.0,
) -> PlaceFieldTrains:
    """Spike times of units firing at their place fields along the animal's path.

    The field gives the rate at every position, running or not, as in
    ``simulation.simulate_session``; only its mean rate (the target ``rate_hz``) and
    information are defined on running time (speed > ``run_speed_cm_s``). The position at
    a time is that of the nearest sample, never interpolated, so a lap teleport stays a
    jump. The running rate is preserved despite refractory removal: the process is drawn
    faster to offset it, exactly for a constant rate and approximately for a time-varying
    field when ``rate * refractory_s`` is not small.

    Parameters
    ----------
    targets : list[UnitTarget]
        ``rate_hz`` is the running rate, ``information_bits`` bits per spike.
    position_cm : NDArray, shape (n_time,)
        Position around the loop.
    position_time : NDArray, shape (n_time,)
        Seconds, increasing.
    speed_cm_s : NDArray, shape (n_time,)
        Defines running time.
    length_cm : float
        Loop length; position beyond it falls in the last bin.
    rng : np.random.Generator
    gain : NDArray, shape (n_time,), optional
        Multiplies the rate sample by sample.
    refractory_s : float, optional
        Dead time after each kept spike.
    run_speed_cm_s : float, optional

    Returns
    -------
    PlaceFieldTrains
        Trains, fields, and the information each field achieved (see its attributes).
    """
    n_bins = int(round(length_cm / GRID_CM))
    position_bin, _, running = loop_bins(
        np.asarray(position_cm), np.asarray(speed_cm_s), length_cm, run_speed_cm_s
    )
    if not running.any():
        raise ValueError(f"no position sample is running (speed > {run_speed_cm_s} cm/s)")
    occupancy = np.bincount(position_bin[running], minlength=n_bins) / running.sum()
    gain = np.ones(position_time.size) if gain is None else np.asarray(gain, float)
    sample_dt = np.median(np.diff(position_time))
    n_steps = int(np.ceil((position_time[-1] + sample_dt - position_time[0]) / STEP_S))
    start = position_time[0] + np.arange(n_steps) * STEP_S
    midpoints = (position_time[1:] + position_time[:-1]) / 2
    sample = np.searchsorted(midpoints, start + STEP_S / 2)  # nearest sample
    bin_at, gain_at = position_bin[sample], gain[sample]
    fields = np.array(
        [draw_field(rng, occupancy, t.rate_hz, t.information_bits) for t in targets]
    ).reshape(len(targets), n_bins)
    trains = []
    for field in fields:
        wanted = field[bin_at] * gain_at
        if np.any(wanted * refractory_s >= 1):
            raise ValueError("a rate of 1 / refractory_s or more cannot be reached")
        drawn = wanted / (1 - wanted * refractory_s)
        steps = np.repeat(np.arange(n_steps), rng.poisson(drawn * STEP_S))
        times = start[steps] + rng.uniform(0, STEP_S, steps.size)
        trains.append(apply_refractory(np.sort(times), refractory_s))
    achieved = np.array([spatial_information(f, occupancy) for f in fields])
    return PlaceFieldTrains(trains, fields, achieved, occupancy)
