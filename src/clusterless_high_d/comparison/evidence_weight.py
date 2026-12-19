"""Whether summed spike evidence deserves its size: the best evidence weight per time window.

A clusterless decoder adds up each spike's identity evidence, ``log f(m, x) - log Lambda(x)``, as if
spikes were independent given position. Over windows of ``w`` consecutive running bins, the best
evidence weight ``b`` maximises the mean over windows of ``log softmax_x(b * summed evidence)`` at the
animal's position; ``b = 1`` means the summed evidence deserves face value and ``b < 1`` that it is
overconfident. The information about position at that weight, ``(mean + log n_bins) / log 2`` bits per
window, is reported beside it.

The shuffles move every spike, with its evidence, to another running bin of the same span at the same
position bin:

``independent``  each spike to a random such bin: every component keeps its rate map over the span,
                 and all dependence between spikes is gone.
``blocks``       the bins of one ``block_bins``-long run of running bins at one position move together
                 to another such run, keeping the dependence inside it.
``by_lap``       the spikes of one component at one position in one lap move together to that position
                 in another lap; components move independently.
``model``        Poisson spikes drawn from the fitted rate maps along the animal's path, each taking the
                 evidence of a recorded spike of its component: checks the measure (about 1 expected).

:func:`dependence_table` runs them in this order from one seed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

WINDOWS_S = (0.002, 0.01, 0.05, 0.2, 0.5)
WEIGHTS = np.geomspace(0.01, 3.0, 60)
DENSITY_BLOCK = 1024  # spikes per mark-density evaluation
LAP_JUMP_CM = 100.0


def spike_log_intensity(
    mixture: Any,
    log_rate_maps: ArrayLike,
    marks: ArrayLike,
    log_background: ArrayLike | None = None,
    block: int = DENSITY_BLOCK,
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Each spike's mark intensity at every position bin, and its most likely component.

    Parameters
    ----------
    mixture : ProbeMarkMixture
        A fitted probe mark mixture (``log_component_density`` and ``weights``).
    log_rate_maps : ArrayLike, shape (n_components, n_bins)
        Log rate of every component at every position bin, Hz.
    marks : ArrayLike, shape (n_spikes, n_channels)
    log_background : ArrayLike, shape (n_spikes,), optional
        Each spike's background intensity ``log beta q(m)``, added to its intensity at every
        position as the package's likelihood adds it. Without it, the mixture alone.
    block : int, optional
        Spikes per density evaluation.

    Returns
    -------
    log_intensity : NDArray, shape (n_spikes, n_bins)
        ``log f(m, x) = log [sum_k N_k(m) exp(log_rate_k(x)) + beta q(m)]``.
    component : NDArray, shape (n_spikes,)
        ``argmax_k log w_k + log N_k(m)``.

    Raises
    ------
    ValueError
        If any intensity is zero or not a number (``log f`` not finite), as where no component fires at a
        position bin and there is no background: the evidence weights would turn NaN.
    """
    log_rate_maps = np.asarray(log_rate_maps, float)
    marks = np.asarray(marks)
    log_weights = np.log(np.asarray(mixture.weights, float))
    peak = log_rate_maps.max(axis=0)
    rate = np.exp(log_rate_maps - peak)
    log_intensity = np.empty((len(marks), log_rate_maps.shape[1]))
    component = np.empty(len(marks), np.intp)
    for start in range(0, len(marks), block):
        rows = slice(start, start + block)
        density = np.asarray(mixture.log_component_density(np.asarray(marks[rows], float)), float)
        component[rows] = (density + log_weights).argmax(axis=1)
        top = density.max(axis=1, keepdims=True)
        log_intensity[rows] = np.log(np.exp(density - top) @ rate) + peak + top
    if log_background is not None:
        log_intensity = np.logaddexp(log_intensity, np.asarray(log_background, float)[:, None])
    if not np.isfinite(log_intensity).all():
        raise ValueError(
            f"log intensity not finite for {int((~np.isfinite(log_intensity)).any(axis=1).sum())} spikes"
        )
    return log_intensity, component


def total_rate(log_rate_maps: ArrayLike) -> NDArray[np.float64]:
    """``Lambda(x)``, the summed rate of all components at every position bin, shape (n_bins,), Hz."""
    return np.exp(np.asarray(log_rate_maps, float)).sum(axis=0)


def identity_evidence(log_intensity: ArrayLike, total_rate_hz: ArrayLike) -> NDArray[np.float32]:
    """Each spike's identity evidence ``log f(m, x) - log Lambda(x)``, as float32.

    Parameters
    ----------
    log_intensity : ArrayLike, shape (n_spikes, n_bins)
        ``log f(m, x)`` (:func:`spike_log_intensity`).
    total_rate_hz : ArrayLike, shape (n_bins,)
        ``Lambda(x)`` (:func:`total_rate`).

    Returns
    -------
    NDArray, shape (n_spikes, n_bins)
    """
    return (np.asarray(log_intensity) - np.log(np.asarray(total_rate_hz, float))).astype(np.float32)


def dependence_subsets(
    amplitude_uv: ArrayLike, depth_um: ArrayLike
) -> dict[str, NDArray[np.bool_]]:
    """The spike subsets scored beside all spikes: two amplitude bands and two depth bands.

    ``60-80 uV`` is every spike under 80 uV (detections start at 60 uV), ``100+ uV`` at least
    100 uV, ``0-1 mm`` under 1000 um and ``1-2.2 mm`` from 1000 to under 2200 um.

    Parameters
    ----------
    amplitude_uv, depth_um : ArrayLike, shape (n_spikes,)
        Peak amplitude and peak-contact depth of each spike.
    """
    amplitude = np.asarray(amplitude_uv, float)
    depth = np.asarray(depth_um, float)
    return {
        "60-80 uV": amplitude < 80,
        "100+ uV": amplitude >= 100,
        "0-1 mm": depth < 1000,
        "1-2.2 mm": (depth >= 1000) & (depth < 2200),
    }


def lap_index(position: ArrayLike, jump_cm: float = LAP_JUMP_CM) -> NDArray[np.intp]:
    """Lap number of every sample of a loop path; a lap ends where the position falls by more than ``jump_cm``.

    Parameters
    ----------
    position : ArrayLike, shape (n_time,)
        Position along the loop, cm.
    """
    return np.r_[0, np.cumsum(np.diff(np.asarray(position, float)) < -jump_cm)]


def _running_rank(running: NDArray[np.bool_], spike_bin: NDArray) -> NDArray[np.intp]:
    """Index of each spike's bin among the running bins; raises if a spike is in a bin that is not."""
    rank = np.full(running.size, -1)
    rank[running] = np.arange(running.sum())
    out = rank[spike_bin]
    if (out < 0).any():
        raise ValueError("every spike must be in a running bin")
    return out


def best_evidence_weight(
    log_likelihood_per_spike: ArrayLike,
    spike_bin: ArrayLike,
    running: ArrayLike,
    bin_position: ArrayLike,
    bin_seconds: float = 0.002,
    windows_s: Sequence[float] = WINDOWS_S,
    weights: ArrayLike = WEIGHTS,
) -> dict[float, tuple[float, float]]:
    """Best evidence weight and the information about position at it, per window length.

    Window ``i`` of length ``w`` bins holds running bins ``i * w .. (i + 1) * w - 1`` (counting running
    bins only, so a window may span a stop); its true position is that of its middle running bin. A
    trailing partial window is dropped.

    Parameters
    ----------
    log_likelihood_per_spike : ArrayLike, shape (n_spikes, n_bins)
        Each spike's evidence about position, e.g. ``log f(m, x) - log Lambda(x)``.
    spike_bin : ArrayLike, shape (n_spikes,)
        Time bin of each spike; every one must be running.
    running : ArrayLike of bool, shape (n_time,)
    bin_position : ArrayLike of int, shape (n_time,)
        Position bin of the animal in each time bin.
    bin_seconds : float, optional
    windows_s : sequence of float, optional
        Window lengths, seconds; each is rounded to whole bins.
    weights : ArrayLike, shape (n_weights,), optional
        The weights searched.

    Returns
    -------
    dict
        Window length (s) to ``(best weight, bits about position per window at it)``. With no spikes
        the weight is undefined (NaN) and the information 0.
    """
    evidence = np.asarray(log_likelihood_per_spike)
    if len(evidence) == 0:
        return {float(window_s): (np.nan, 0.0) for window_s in windows_s}
    running = np.asarray(running, bool)
    bin_position = np.asarray(bin_position)
    weights = np.asarray(weights, float)
    running_bins = np.flatnonzero(running)
    rank = _running_rank(running, np.asarray(spike_bin))
    n_bins = evidence.shape[1]
    out = {}
    for window_s in windows_s:
        w = int(round(window_s / bin_seconds))
        group = rank // w
        n_windows = len(running_bins) // w
        keep = group < n_windows
        order = np.argsort(group[keep], kind="stable")
        sorted_group = group[keep][order]
        starts = np.flatnonzero(np.r_[True, np.diff(sorted_group) > 0])
        summed = np.zeros((n_windows, n_bins))
        if len(starts):
            summed[sorted_group[starts]] = np.add.reduceat(
                evidence[keep][order], starts, axis=0, dtype=np.float64
            )
        truth = bin_position[running_bins[np.arange(n_windows) * w + w // 2]]
        scores = []
        for b in weights:
            z = b * summed
            scores.append((z[np.arange(n_windows), truth] - np.logaddexp.reduce(z, axis=1)).mean())
        best = int(np.argmax(scores))
        out[float(window_s)] = (
            float(weights[best]),
            float((scores[best] + np.log(n_bins)) / np.log(2)),
        )
    return out


def _bins_by_position(
    running: NDArray[np.bool_], bin_position: NDArray, n_positions: int
) -> list[NDArray[np.intp]]:
    running_bins = np.flatnonzero(running)
    return [running_bins[bin_position[running_bins] == x] for x in range(n_positions)]


def shuffle_independent(
    spike_bin: ArrayLike,
    running: ArrayLike,
    bin_position: ArrayLike,
    n_positions: int,
    rng: np.random.Generator,
) -> NDArray[np.intp]:
    """Move every spike to a random running bin at its position bin.

    Parameters
    ----------
    spike_bin : ArrayLike, shape (n_spikes,)
        Running time bin of each spike.
    running : ArrayLike of bool, shape (n_time,)
    bin_position : ArrayLike of int, shape (n_time,)
    n_positions : int
    rng : numpy.random.Generator

    Returns
    -------
    NDArray, shape (n_spikes,)
        The new time bin of each spike.
    """
    spike_bin = np.asarray(spike_bin)
    bin_position = np.asarray(bin_position)
    by_position = _bins_by_position(np.asarray(running, bool), bin_position, n_positions)
    spike_position = bin_position[spike_bin]
    out = np.empty(len(spike_bin), np.intp)
    for x in range(n_positions):
        here = spike_position == x
        out[here] = rng.choice(by_position[x], here.sum())
    return out


def shuffle_blocks(
    spike_bin: ArrayLike,
    running: ArrayLike,
    bin_position: ArrayLike,
    n_positions: int,
    block_bins: int,
    rng: np.random.Generator,
) -> NDArray[np.intp]:
    """Move the running bins of each block at one position together to another block there.

    A block is the set of running bins at position bin ``x`` whose time bin divided by ``block_bins``
    is the same. Each block draws a destination block at ``x`` (with replacement); its ``i``-th bin of
    ``s`` goes to the destination's ``(i * d) // s``-th bin of ``d``.

    Parameters
    ----------
    spike_bin, running, bin_position, n_positions, rng
        As :func:`shuffle_independent`.
    block_bins : int

    Returns
    -------
    NDArray, shape (n_spikes,)
        The new time bin of each spike.
    """
    running = np.asarray(running, bool)
    destination = np.full(running.size, -1)
    for bins in _bins_by_position(running, np.asarray(bin_position), n_positions):
        if len(bins) == 0:
            continue
        keys = np.unique(bins // block_bins)
        blocks = {k: bins[bins // block_bins == k] for k in keys}
        for k, k2 in zip(keys, rng.choice(keys, len(keys)), strict=True):
            source, target = blocks[k], blocks[k2]
            destination[source] = target[np.arange(len(source)) * len(target) // len(source)]
    return destination[np.asarray(spike_bin)]


def shuffle_by_lap(
    spike_bin: ArrayLike,
    running: ArrayLike,
    bin_position: ArrayLike,
    n_positions: int,
    lap: ArrayLike,
    spike_component: ArrayLike,
    n_components: int,
    rng: np.random.Generator,
) -> NDArray[np.intp]:
    """Move each component's spikes at one position in one lap together to that position in another lap.

    For every position bin, each (component, lap) pair draws a destination lap among the laps that
    ran there; each spike then goes to a random running bin of its destination lap at that position.

    Parameters
    ----------
    spike_bin, running, bin_position, n_positions, rng
        As :func:`shuffle_independent`.
    lap : ArrayLike of int, shape (n_time,)
        Lap of every time bin (:func:`lap_index`).
    spike_component : ArrayLike of int, shape (n_spikes,)
    n_components : int

    Returns
    -------
    NDArray, shape (n_spikes,)
        The new time bin of each spike.
    """
    spike_bin = np.asarray(spike_bin)
    bin_position = np.asarray(bin_position)
    lap = np.asarray(lap)
    spike_component = np.asarray(spike_component)
    spike_lap = lap[spike_bin]
    spike_position = bin_position[spike_bin]
    n_laps = lap.max() + 1
    out = np.empty(len(spike_bin), np.intp)
    for x, bins in enumerate(
        _bins_by_position(np.asarray(running, bool), bin_position, n_positions)
    ):
        if len(bins) == 0:
            continue
        laps = np.unique(lap[bins])
        in_lap = {k: bins[lap[bins] == k] for k in laps}
        here = np.flatnonzero(spike_position == x)
        target = rng.choice(laps, (n_components, n_laps))[spike_component[here], spike_lap[here]]
        for k in laps:
            moved = here[target == k]
            out[moved] = rng.choice(in_lap[k], len(moved))
    return out


def model_spikes(
    log_rate_maps: ArrayLike,
    spike_component: ArrayLike,
    running: ArrayLike,
    bin_position: ArrayLike,
    bin_seconds: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Poisson spikes of every component along the animal's running path, each lent a recorded spike.

    Parameters
    ----------
    log_rate_maps : ArrayLike, shape (n_components, n_positions)
    spike_component : ArrayLike of int, shape (n_spikes,)
        Component of each recorded spike; a component with none draws no model spikes.
    running : ArrayLike of bool, shape (n_time,)
    bin_position : ArrayLike of int, shape (n_time,)
    bin_seconds : float
    rng : numpy.random.Generator

    Returns
    -------
    time_bin : NDArray, shape (n_model_spikes,)
        Running time bin of each model spike.
    source : NDArray, shape (n_model_spikes,)
        The recorded spike (index into ``spike_component``) whose evidence it takes.
    """
    rate = np.exp(np.asarray(log_rate_maps, float))
    spike_component = np.asarray(spike_component)
    running_bins = np.flatnonzero(np.asarray(running, bool))
    pool = [np.flatnonzero(spike_component == k) for k in range(rate.shape[0])]
    count = rng.poisson(rate[:, np.asarray(bin_position)[running_bins]] / (1.0 / bin_seconds))
    component, column = np.nonzero(count)
    repeats = count[component, column]
    component, column = np.repeat(component, repeats), np.repeat(column, repeats)
    has_pool = np.array([len(p) > 0 for p in pool])[component]
    component, column = component[has_pool], column[has_pool]
    source = np.array([pool[k][rng.integers(len(pool[k]))] for k in component], np.intp)
    return running_bins[column], source


def dependence_table(
    log_likelihood_per_spike: ArrayLike,
    spike_bin: ArrayLike,
    running: ArrayLike,
    bin_position: ArrayLike,
    lap: ArrayLike,
    spike_component: ArrayLike,
    log_rate_maps: ArrayLike,
    subsets: Mapping[str, ArrayLike] | None = None,
    bin_seconds: float = 0.002,
    windows_s: Sequence[float] = WINDOWS_S,
    block_seconds: float = 0.05,
    seed: int = 0,
) -> dict[str, dict[float, tuple[float, float]]]:
    """The best evidence weight of recorded spikes and of each shuffle, from one seed.

    The shuffles draw from one ``numpy.random.default_rng(seed)`` in the order ``independent``,
    ``blocks``, ``by_lap``, ``model``.

    Parameters
    ----------
    log_likelihood_per_spike : ArrayLike, shape (n_spikes, n_positions)
    spike_bin : ArrayLike, shape (n_spikes,)
        Running time bin of each spike.
    running : ArrayLike of bool, shape (n_time,)
    bin_position : ArrayLike of int, shape (n_time,)
    lap : ArrayLike of int, shape (n_time,)
    spike_component : ArrayLike of int, shape (n_spikes,)
    log_rate_maps : ArrayLike, shape (n_components, n_positions)
    subsets : mapping of str to ArrayLike of bool, shape (n_spikes,), optional
        Named spike subsets, each scored as recorded (``"real, NAME"``) and after the independent
        shuffle (``"independent, NAME"``).
    bin_seconds, windows_s
        As :func:`best_evidence_weight`.
    block_seconds : float, optional
        Block length of the ``blocks`` shuffle.
    seed : int, optional

    Returns
    -------
    dict
        Row name (``real``, ``independent``, ``blocks``, ``by_lap``, ``model``, then the subsets) to
        :func:`best_evidence_weight`'s result.
    """
    evidence = np.asarray(log_likelihood_per_spike)
    spike_bin = np.asarray(spike_bin)
    n_positions = evidence.shape[1]
    log_rate_maps = np.asarray(log_rate_maps, float)
    rng = np.random.default_rng(seed)

    def score(bins: NDArray, values: NDArray) -> dict[float, tuple[float, float]]:
        return best_evidence_weight(values, bins, running, bin_position, bin_seconds, windows_s)

    args = (spike_bin, running, bin_position, n_positions)
    independent = shuffle_independent(*args, rng)
    block_bins = int(round(block_seconds / bin_seconds))
    rows = {
        "real": score(spike_bin, evidence),
        "independent": score(independent, evidence),
        "blocks": score(shuffle_blocks(*args, block_bins, rng), evidence),
        "by_lap": score(
            shuffle_by_lap(*args, lap, spike_component, log_rate_maps.shape[0], rng), evidence
        ),
    }
    model_bin, source = model_spikes(
        log_rate_maps, spike_component, running, bin_position, bin_seconds, rng
    )
    rows["model"] = score(model_bin, evidence[source])
    for name, subset in (subsets or {}).items():
        subset = np.asarray(subset, bool)
        rows[f"real, {name}"] = score(spike_bin[subset], evidence[subset])
        rows[f"independent, {name}"] = score(independent[subset], evidence[subset])
    return rows
