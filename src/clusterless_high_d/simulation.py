"""Simulated sessions on a loop: known place fields, recorded waveforms and behaviour.

The animal's path is the recording's. Every sorted cell gets a random place field with
its own running rate and its own (cross-validated) spatial information, fires as a
Poisson process, and takes the waveform of each spike from its recorded spikes. Spikes
that belong to no cell keep their waveforms and get random times.

Waveforms are drawn within the same block of the session as the simulated spike, so a
waveform seen in training never appears in held-out time when the blocks are the folds.

``gain`` multiplies every rate by a common factor, e.g. the recording's own
(:func:`shared_gain`), to add theta and bursts. The simulation has no sequences: cells
fire at the animal's position only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

GRID_CM = 1.0


def circular_kernel(n_bins: int, sd_bins: float) -> NDArray[np.float64]:
    """Gaussian smoothing matrix on a ring of ``n_bins``, peak 1."""
    index = np.arange(n_bins)
    distance = np.abs(index[:, None] - index)
    distance = np.minimum(distance, n_bins - distance)
    return np.exp(-0.5 * (distance / sd_bins) ** 2)


def spatial_information(rate: NDArray, occupancy: NDArray) -> float:
    """Information a spike carries about position, bits. ``occupancy`` sums to 1."""
    relative = rate / (occupancy @ rate)
    return float(occupancy @ (relative * np.log2(np.maximum(relative, 1e-12))))


def random_field(
    rng: np.random.Generator, occupancy: NDArray, mean_rate: float, information: float
) -> NDArray[np.float64]:
    """Place field of 1-3 bumps with a given mean rate and spatial information.

    Parameters
    ----------
    rng : np.random.Generator
    occupancy : NDArray, shape (n_bins,)
        Share of time per position bin of ``GRID_CM``.
    mean_rate : float
        Hz, averaged over the occupancy.
    information : float
        Bits per spike. A field that cannot reach it gets the most its bumps allow.

    Returns
    -------
    rate : NDArray, shape (n_bins,)
    """
    n_bins = occupancy.size
    grid = np.arange(n_bins) + 0.5
    bumps = np.zeros(n_bins)
    for _ in range(rng.integers(1, 4)):
        offset = np.abs(grid - rng.uniform(0, n_bins))
        offset = np.minimum(offset, n_bins - offset)
        bumps += rng.uniform(0.5, 1) * np.exp(-0.5 * (offset / rng.uniform(12, 35)) ** 2)
    bumps /= occupancy @ bumps
    low, high = 0.0, 0.995
    for _ in range(40):  # information grows with the depth of the bumps
        depth = (low + high) / 2
        if spatial_information(1 - depth + depth * bumps, occupancy) < information:
            low = depth
        else:
            high = depth
    return mean_rate * (1 - low + low * bumps)


def shared_gain(
    counts: NDArray, position_bin: NDArray, running: NDArray, n_bins: int, sd_bins: float = 2.0
) -> NDArray[np.float64]:
    """Total spike count over the count expected from position, both smoothed in time.

    Parameters
    ----------
    counts : NDArray, shape (n_time,)
        Spikes of the whole shank per decode bin.
    position_bin : NDArray[np.intp], shape (n_time,)
    running : NDArray[np.bool_], shape (n_time,)
        Bins that define the expected count.
    n_bins : int
        Position bins around the loop.
    sd_bins : float, optional
        Smoothing in decode bins.
    """
    kernel = circular_kernel(n_bins, 8.0)
    spikes = np.bincount(position_bin[running], counts[running], n_bins)
    visits = np.bincount(position_bin[running], minlength=n_bins)
    expected = ((kernel @ spikes) / (kernel @ visits))[position_bin]
    smoothed = gaussian_filter1d(counts.astype(float), sd_bins)
    return smoothed / gaussian_filter1d(expected, sd_bins)


def pick_waveforms(
    rng: np.random.Generator, spike_block: NDArray, donors: NDArray, donor_block: NDArray
) -> NDArray[np.intp]:
    """A recorded spike of the same block for each simulated one; -1 with fewer than 3.

    Each recorded spike is used once before any is used again.
    """
    chosen = np.full(spike_block.size, -1)
    for block in np.unique(spike_block):
        wanted = np.flatnonzero(spike_block == block)
        pool = donors[donor_block == block]
        if pool.size < 3:
            continue
        once = rng.permutation(pool)[: wanted.size]
        again = rng.choice(pool, wanted.size - once.size)
        chosen[wanted] = np.concatenate([once, again])
    return chosen


@dataclass(frozen=True)
class SimulatedSession:
    """Simulated spikes in time order, and what generated them.

    Attributes
    ----------
    spike_times : NDArray, shape (n_spikes,)
    source : NDArray[np.intp], shape (n_spikes,)
        Recorded spike whose waveform each simulated spike has.
    cell : NDArray[np.intp], shape (n_spikes,)
        Row of ``fields``; -1 for spikes of no cell.
    fields : NDArray, shape (n_cells, n_bins)
        True rates, Hz, in position bins of ``GRID_CM``.
    units : NDArray, shape (n_cells,)
        Sorted unit each cell stands for.
    n_dropped : int
        Spikes left out because their block had too few recorded waveforms.
    """

    spike_times: NDArray[np.float64]
    source: NDArray[np.intp]
    cell: NDArray[np.intp]
    fields: NDArray[np.float64]
    units: NDArray
    n_dropped: int


def loop_bins(
    position: NDArray, speed: NDArray, length_cm: float, run_speed: float = 4.0
) -> tuple[NDArray, NDArray, NDArray]:
    """Place bin, lap number and running flag of each time bin on a loop.

    Returns
    -------
    position_bin : NDArray, shape (n_time,), int
        ``GRID_CM`` bins around the loop.
    lap : NDArray, shape (n_time,), int
        Laps completed, a drop of more than a quarter loop starting the next.
    running : NDArray, shape (n_time,), bool
        ``speed > run_speed``.
    """
    n_bins = int(round(length_cm / GRID_CM))
    position_bin = np.clip((position / GRID_CM).astype(int), 0, n_bins - 1)
    lap = np.concatenate([[0], np.cumsum(np.diff(position) < -length_cm / 4)])
    return position_bin, lap, speed > run_speed


def _tuning_information(
    spike_bin: NDArray, position_bin: NDArray, lap: NDArray, running: NDArray, n_bins: int
) -> float:
    """Information per spike of fields from odd laps scored on even laps, and the reverse."""
    kernel = circular_kernel(n_bins, 8.0)
    total = 0.0
    for parity in (0, 1):
        fit, test = running & (lap % 2 == parity), running & (lap % 2 != parity)
        in_fit = lap[spike_bin] % 2 == parity
        visits = np.bincount(position_bin[fit], minlength=n_bins)
        spikes = np.bincount(position_bin[spike_bin[in_fit]], minlength=n_bins)
        prior = 25 * spike_bin.size / running.sum()  # 25 bins at the cell's mean rate
        field = (kernel @ spikes + prior) / (kernel @ visits + 25)
        test_visits = np.bincount(position_bin[test], minlength=n_bins)
        mean = (field @ test_visits) / test_visits.sum()
        total += np.log2(field[position_bin[spike_bin[~in_fit]]] / mean).sum()
    return max(total / spike_bin.size, 0.0)


def simulate_session(
    rng: np.random.Generator,
    time: NDArray,
    position: NDArray,
    speed: NDArray,
    spike_times: NDArray,
    unit: NDArray,
    length_cm: float,
    run_speed: float = 4.0,
    n_blocks: int = 5,
    min_spikes: int = 50,
    gain: NDArray | None = None,
) -> SimulatedSession:
    """Simulate one session from a recorded one.

    Parameters
    ----------
    rng : np.random.Generator
    time : NDArray, shape (n_time,)
        Centres of regular decode bins, seconds.
    position : NDArray, shape (n_time,)
        Position around the loop, cm, in ``[0, length_cm]``.
    speed : NDArray, shape (n_time,)
    spike_times : NDArray, shape (n_recorded,)
        Recorded spikes inside the grid.
    unit : NDArray, shape (n_recorded,)
        Sorted unit of each recorded spike, negative for none.
    length_cm, run_speed : float
    n_blocks : int, optional
        Contiguous blocks that never share a waveform.
    min_spikes : int, optional
        Units with fewer spikes count as belonging to no cell.
    gain : NDArray, shape (n_time,), optional
        Common factor on every rate.
    """
    n_time, n_bins = time.size, int(round(length_cm / GRID_CM))
    step = (time[-1] - time[0]) / (n_time - 1)
    position_bin, lap, running = loop_bins(position, speed, length_cm, run_speed)
    block = np.minimum(np.arange(n_time) * n_blocks // n_time, n_blocks - 1)
    gain = np.ones(n_time) if gain is None else gain
    occupancy = np.bincount(position_bin[running], minlength=n_bins) / running.sum()
    recorded_bin = np.clip(np.round((spike_times - time[0]) / step).astype(int), 0, n_time - 1)

    def place(bins: NDArray) -> NDArray:
        return time[bins] + rng.uniform(-step / 2, step / 2, bins.size)

    names, size = np.unique(unit[unit >= 0], return_counts=True)
    names = names[size >= min_spikes]
    times, sources, cells, fields, kept = [], [], [], [], []
    n_dropped = 0
    for name in names:
        donors = np.flatnonzero(unit == name)
        in_run = recorded_bin[donors][running[recorded_bin[donors]]]
        if in_run.size == 0:
            continue
        information = _tuning_information(in_run, position_bin, lap, running, n_bins)
        rate = in_run.size / (running.sum() * step)
        field = random_field(rng, occupancy, rate, information)
        bins = np.repeat(np.arange(n_time), rng.poisson(field[position_bin] * gain * step))
        source = pick_waveforms(rng, block[bins], donors, block[recorded_bin[donors]])
        n_dropped += int((source < 0).sum())
        bins, source = bins[source >= 0], source[source >= 0]
        times.append(place(bins))
        sources.append(source)
        cells.append(np.full(bins.size, len(fields)))
        fields.append(field)
        kept.append(name)
    rest = np.flatnonzero(~np.isin(unit, kept))
    rest_bins = np.empty(rest.size, int)
    for b in range(n_blocks):
        mine, candidates = block[recorded_bin[rest]] == b, np.flatnonzero(block == b)
        weight = gain[candidates] / gain[candidates].sum()
        rest_bins[mine] = rng.choice(candidates, mine.sum(), p=weight)
    times.append(place(rest_bins))
    sources.append(rest)
    cells.append(np.full(rest.size, -1))
    order = np.argsort(np.concatenate(times), kind="stable")
    return SimulatedSession(
        np.concatenate(times)[order],
        np.concatenate(sources)[order],
        np.concatenate(cells)[order],
        np.array(fields),
        np.array(kept),
        n_dropped,
    )
