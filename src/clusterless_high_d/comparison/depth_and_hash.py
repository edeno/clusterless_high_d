"""Where along the shank, and in which spikes, a clusterless fit's position information sits.

Hash and sorted spikes
    :func:`match_to_sorted_units` labels each detection with the sorted unit that has a spike within
    ``tolerance_s`` and ``depth_window_um`` of it (or -1, hash). :func:`spike_information_bits` gives each
    held-out spike's identity information about the animal's position, and :func:`information_rate` sums
    it over a group of running spikes; :func:`information_table` gives it for the sorted, hash and
    amplitude groups, and :func:`hash_information_share` the hash's share of the total. On a simulated
    recording, :func:`pair_detections_to_planted` gives the true labels.
Depth
    :func:`group_evidence` sums identity evidence per time bin for groups of spikes (by amplitude and
    depth, :func:`amplitude_depth_groups`); :func:`information_by_depth` decodes the held-out span with
    parts of the shank left out, for clusterless evidence and for sorted units.
    :func:`map_agreement_by_depth` asks, on training laps only, whether sorted units' maps repeat
    between odd and even laps and between the first and second half of training.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

SORTED_TOLERANCE_S = 2.5e-4
SORTED_DEPTH_UM = 60.0
MIN_UNIT_SPIKES = 50
ECHO_S = 1e-3
ECHO_UM = 200.0
ECHO_NEIGHBOURS = 59
INFORMATION_BLOCK_S = 10.0
AMPLITUDE_EDGES_UV = (80.0, 100.0, 150.0)
DEPTH_EDGES_UM = (1000.0, 2200.0)
UNIT_DEPTH_EDGES_UM = (0.0, 600.0, 1000.0, 1400.0, 1800.0, 2200.0, 3300.0)
TABLE_AMPLITUDE_BANDS_UV = ((60, 80), (80, 100), (100, 150), (150, 9999))


def match_to_sorted_units(
    detection_time: ArrayLike,
    detection_depth_um: ArrayLike,
    unit_spike_times: Sequence[ArrayLike],
    unit_depth_um: ArrayLike,
    unit_id: ArrayLike,
    window: tuple[float, float],
    tolerance_s: float = SORTED_TOLERANCE_S,
    depth_window_um: float = SORTED_DEPTH_UM,
    min_spikes: int = MIN_UNIT_SPIKES,
) -> NDArray[np.int64]:
    """The sorted unit each detection is a spike of, or -1 (hash).

    A detection belongs to a unit if its peak contact is within ``depth_window_um`` of the unit's peak
    depth and a spike of the unit lies within ``tolerance_s`` of it; of several such units, the one with
    the nearest spike wins (the earlier unit on a tie). Units with fewer than ``min_spikes`` spikes
    strictly inside ``window`` are not used.

    Parameters
    ----------
    detection_time : ArrayLike, shape (n_detections,)
        Sorted, seconds.
    detection_depth_um : ArrayLike, shape (n_detections,)
        Depth of each detection's peak contact.
    unit_spike_times : sequence of ArrayLike, each shape (n_spikes_u,)
        Sorted spike times of every unit, on the detections' clock (any lag between a unit's spike
        time and its detected peak already added).
    unit_depth_um : ArrayLike, shape (n_units,)
    unit_id : ArrayLike of int, shape (n_units,)
        The label given to each unit's detections.
    window : (float, float)
    tolerance_s, depth_window_um : float, optional
    min_spikes : int, optional

    Returns
    -------
    NDArray, shape (n_detections,)
    """
    time = np.asarray(detection_time, float)
    depth = np.asarray(detection_depth_um, float)
    label = np.full(len(time), -1, np.int64)
    best = np.full(len(time), tolerance_s)
    order = np.argsort(depth, kind="stable")
    sorted_depth = depth[order]
    for spikes, unit_depth, unit in zip(
        unit_spike_times, np.asarray(unit_depth_um, float), np.asarray(unit_id), strict=True
    ):
        spikes = np.asarray(spikes, float)
        spikes = spikes[(spikes > window[0]) & (spikes < window[1])]
        if len(spikes) < min_spikes:
            continue
        near = np.sort(
            order[
                np.searchsorted(sorted_depth, unit_depth - depth_window_um) : np.searchsorted(
                    sorted_depth, unit_depth + depth_window_um, "right"
                )
            ]
        )
        after = np.clip(np.searchsorted(spikes, time[near]), 1, len(spikes) - 1)
        gap = np.minimum(abs(spikes[after] - time[near]), abs(spikes[after - 1] - time[near]))
        closer = gap < best[near]
        label[near[closer]] = unit
        best[near[closer]] = gap[closer]
    return label


def pair_detections_to_planted(
    detection_time: ArrayLike, planted_time: ArrayLike, tolerance_s: float
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Which detections are a planted spike's own detection, and which are within reach of one.

    Each planted spike claims its nearest detection within ``tolerance_s``, so a planted spike
    accounts for at most one detection; several planted spikes may claim the same one. A detection
    within reach that no planted spike claims is a second detection of a planted spike.

    Parameters
    ----------
    detection_time : ArrayLike, shape (n_detections,)
        Sorted, seconds.
    planted_time : ArrayLike, shape (n_planted,)
        Planted spike times of all units, seconds.
    tolerance_s : float

    Returns
    -------
    paired : NDArray of bool, shape (n_detections,)
    within_reach : NDArray of bool, shape (n_detections,)
        A planted spike lies within ``tolerance_s``; implied by ``paired``.
    """
    time = np.asarray(detection_time, float)
    planted = np.sort(np.asarray(planted_time, float))
    after = np.clip(np.searchsorted(time, planted), 1, len(time) - 1)
    before = after - 1
    nearest = np.where(abs(time[after] - planted) < abs(planted - time[before]), after, before)
    paired = np.zeros(len(time), bool)
    paired[nearest[abs(time[nearest] - planted) <= tolerance_s]] = True
    after = np.clip(np.searchsorted(planted, time), 1, len(planted) - 1)
    gap = np.minimum(abs(planted[after] - time), abs(time - planted[after - 1]))
    return paired, gap <= tolerance_s


def near_sorted_detection(
    detection_time: ArrayLike,
    detection_depth_um: ArrayLike,
    is_sorted: ArrayLike,
    within_s: float = ECHO_S,
    within_um: float = ECHO_UM,
    neighbours: int = ECHO_NEIGHBOURS,
) -> NDArray[np.bool_]:
    """Which hash detections are within ``within_s`` and ``within_um`` of a sorted detection.

    Only the ``neighbours`` detections on either side in time order are compared.

    Parameters
    ----------
    detection_time : ArrayLike, shape (n_detections,)
        Sorted, seconds.
    detection_depth_um : ArrayLike, shape (n_detections,)
    is_sorted : ArrayLike of bool, shape (n_detections,)

    Returns
    -------
    NDArray of bool, shape (n_detections,)
        False for every sorted detection.
    """
    time = np.asarray(detection_time, float)
    depth = np.asarray(detection_depth_um, float)
    is_sorted = np.asarray(is_sorted, bool)
    near = np.zeros(len(time), bool)
    hash_ = np.flatnonzero(~is_sorted)
    for d in range(1, neighbours + 1):
        for a, step in ((hash_[hash_ >= d], -d), (hash_[hash_ < len(time) - d], d)):
            near[a] |= (
                is_sorted[a + step]
                & (abs(time[a + step] - time[a]) < within_s)
                & (abs(depth[a + step] - depth[a]) < within_um)
            )
    return near


def training_occupancy(
    position_time: ArrayLike,
    position: ArrayLike,
    speed: ArrayLike,
    held_span: tuple[float, float],
    place_bin_centers: ArrayLike,
    run_speed: float = 4.0,
    stride: int = 5,
) -> NDArray[np.float64]:
    """Share of running tracking samples outside the held-out span at each place bin.

    Parameters
    ----------
    position_time, position, speed : ArrayLike, shape (n_samples,)
        Tracking samples; position along the track, cm; speed, cm/s.
    held_span : (float, float)
        ``[start, stop)`` of the held-out span, seconds.
    place_bin_centers : ArrayLike, shape (n_bins,)
    run_speed : float, optional
    stride : int, optional
        Every ``stride``-th running sample is counted.

    Returns
    -------
    NDArray, shape (n_bins,)
        Sums to 1.
    """
    t = np.asarray(position_time, float)
    speed = np.asarray(speed, float)
    run = np.isfinite(speed) & (speed > run_speed) & ~((t >= held_span[0]) & (t < held_span[1]))
    centers = np.asarray(place_bin_centers, float)
    nearest = np.abs(np.subtract.outer(np.asarray(position, float)[run][::stride], centers)).argmin(
        1
    )
    return np.bincount(nearest, minlength=len(centers)) / len(nearest)


def spike_information_bits(
    log_intensity: ArrayLike,
    total_rate: ArrayLike,
    position_bin: ArrayLike,
    occupancy: ArrayLike,
) -> NDArray[np.float64]:
    """Identity information of each spike about the animal's position, bits.

    ``log2[f(m, x*) / Lambda(x*)] - log2[sum_x o(x) f(m, x) / sum_x o(x) Lambda(x)]``, where ``x*`` is
    the animal's place bin and ``o`` the training occupancy.

    Parameters
    ----------
    log_intensity : ArrayLike, shape (n_spikes, n_bins)
        ``log f(m, x)``.
    total_rate : ArrayLike, shape (n_bins,)
        ``Lambda(x)``, Hz.
    position_bin : ArrayLike of int, shape (n_spikes,)
        ``x*`` of each spike.
    occupancy : ArrayLike, shape (n_bins,)

    Returns
    -------
    NDArray, shape (n_spikes,)
    """
    log_f = np.asarray(log_intensity)
    total = np.asarray(total_rate, float)
    occupancy = np.asarray(occupancy, float)
    position_bin = np.asarray(position_bin)
    top = log_f.max(axis=1)
    mean = np.log(np.exp(log_f - top[:, None]) @ occupancy) + top - np.log(total @ occupancy)
    at = log_f[np.arange(len(log_f)), position_bin] - np.log(total)[position_bin]
    return (at - mean) / np.log(2)


def information_rate(
    bits: ArrayLike,
    group: ArrayLike,
    spike_time: ArrayLike,
    running_seconds: float,
    block_seconds: float = INFORMATION_BLOCK_S,
) -> tuple[float, float, float, float]:
    """Mean bits per spike of a group of running spikes, its standard error, bits/s and spikes/s.

    Parameters
    ----------
    bits : ArrayLike, shape (n_spikes,)
        :func:`spike_information_bits`.
    group : ArrayLike of bool, shape (n_spikes,)
        The spikes counted (running spikes only).
    spike_time : ArrayLike, shape (n_spikes,)
        Seconds; the standard error is over blocks ``floor(t / block_seconds)``.
    running_seconds : float
        Running time of the span; the rates are per running second.
    block_seconds : float, optional

    Returns
    -------
    (bits per spike, standard error, bits/s, spikes/s)
        An empty group has NaN bits per spike and standard error, and zero rates.
    """
    bits = np.asarray(bits, float)
    group = np.asarray(group, bool)
    if not group.any():
        return (np.nan, np.nan, 0.0, 0.0)
    block = (np.asarray(spike_time, float) // block_seconds).astype(int)
    index = np.unique(block[group], return_inverse=True)[1]
    total, count = np.bincount(index, bits[group]), np.bincount(index)
    mean = total.sum() / count.sum()
    error = np.sqrt(((total - mean * count) ** 2).sum()) / count.sum()
    return (
        float(mean),
        float(error),
        float(bits[group].sum() / running_seconds),
        float(group.sum() / running_seconds),
    )


def information_table(
    bits: ArrayLike,
    is_sorted: ArrayLike,
    near_sorted: ArrayLike,
    amplitude_uv: ArrayLike,
    running: ArrayLike,
    spike_time: ArrayLike,
    running_seconds: float,
) -> dict[str, tuple[float, float, float, float]]:
    """:func:`information_rate` of the running spikes in each group of the hash information table.

    The groups are ``all`` (every spike of positive amplitude), ``sorted``, ``hash``, ``hash, not
    near a sorted spike``, and ``sorted LOW-HIGH`` / ``hash LOW-HIGH`` for the amplitude bands
    ``TABLE_AMPLITUDE_BANDS_UV`` (``[LOW, HIGH)`` uV).

    Parameters
    ----------
    bits : ArrayLike, shape (n_spikes,)
        :func:`spike_information_bits`.
    is_sorted : ArrayLike of bool, shape (n_spikes,)
    near_sorted : ArrayLike of bool, shape (n_spikes,)
        :func:`near_sorted_detection`.
    amplitude_uv : ArrayLike, shape (n_spikes,)
    running : ArrayLike of bool, shape (n_spikes,)
    spike_time, running_seconds
        As :func:`information_rate`.

    Returns
    -------
    dict
        Group name to :func:`information_rate`, every group listed even when empty.
    """
    is_sorted = np.asarray(is_sorted, bool)
    near_sorted = np.asarray(near_sorted, bool)
    amplitude = np.asarray(amplitude_uv, float)
    running = np.asarray(running, bool)
    groups = {
        "all": amplitude > 0,
        "sorted": is_sorted,
        "hash": ~is_sorted,
        "hash, not near a sorted spike": ~is_sorted & ~near_sorted,
    }
    for low, high in TABLE_AMPLITUDE_BANDS_UV:
        band = (amplitude >= low) & (amplitude < high)
        groups[f"sorted {low}-{high}"] = is_sorted & band
        groups[f"hash {low}-{high}"] = ~is_sorted & band
    return {
        name: information_rate(bits, group & running, spike_time, running_seconds)
        for name, group in groups.items()
    }


def hash_information_share(
    bits: ArrayLike,
    is_sorted: ArrayLike,
    running: ArrayLike,
    spike_time: ArrayLike,
    running_seconds: float,
) -> dict[str, object]:
    """The hash's share of the identity information of all running spikes (bits/s over bits/s).

    Parameters
    ----------
    bits : ArrayLike, shape (n_spikes,)
    is_sorted : ArrayLike of bool, shape (n_spikes,)
        A truth label or :func:`match_to_sorted_units` ``>= 0``; every other spike is hash.
    running : ArrayLike of bool, shape (n_spikes,)
        Whether each spike falls in a running bin.
    spike_time, running_seconds
        As :func:`information_rate`.

    Returns
    -------
    dict
        ``all``, ``sorted``, ``hash``: :func:`information_rate` tuples; ``hash_share``.
    """
    is_sorted = np.asarray(is_sorted, bool)
    running = np.asarray(running, bool)
    out: dict[str, object] = {
        name: information_rate(bits, running & group, spike_time, running_seconds)
        for name, group in (
            ("all", np.ones_like(running)),
            ("sorted", is_sorted),
            ("hash", ~is_sorted),
        )
    }
    out["hash_share"] = out["hash"][2] / out["all"][2]  # type: ignore[index]
    return out


def amplitude_depth_groups(
    amplitude_uv: ArrayLike,
    depth_um: ArrayLike,
    amplitude_edges: Sequence[float] = AMPLITUDE_EDGES_UV,
    depth_edges: Sequence[float] = DEPTH_EDGES_UM,
) -> NDArray[np.intp]:
    """Group of each spike, ``amplitude band * n_depth_bands + depth band``.

    Bands are ``numpy.digitize`` of the edges: with the defaults, amplitude 60-80, 80-100, 100-150, 150+
    uV and depth 0-1.0, 1.0-2.2, 2.2+ mm, 12 groups.
    """
    n_depth = len(depth_edges) + 1
    return np.digitize(amplitude_uv, amplitude_edges) * n_depth + np.digitize(depth_um, depth_edges)


def group_evidence(
    log_likelihood_per_spike: ArrayLike,
    spike_bin: ArrayLike,
    group: ArrayLike,
    n_groups: int,
    n_time: int,
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Summed evidence and spike count per time bin for each group of spikes.

    Parameters
    ----------
    log_likelihood_per_spike : ArrayLike, shape (n_spikes, n_bins)
    spike_bin : ArrayLike of int, shape (n_spikes,)
    group : ArrayLike of int, shape (n_spikes,)
    n_groups, n_time : int

    Returns
    -------
    evidence : NDArray, shape (n_groups, n_time, n_bins)
        Float32, each group summed in float64.
    count : NDArray, shape (n_groups, n_time)
    """
    evidence_per_spike = np.asarray(log_likelihood_per_spike)
    spike_bin = np.asarray(spike_bin)
    group = np.asarray(group)
    evidence = np.zeros((n_groups, n_time, evidence_per_spike.shape[1]), np.float32)
    count = np.zeros((n_groups, n_time), np.int64)
    for g in range(n_groups):
        members = group == g
        summed = np.zeros((n_time, evidence_per_spike.shape[1]))
        np.add.at(summed, spike_bin[members], evidence_per_spike[members])
        evidence[g] = summed
        count[g] = np.bincount(spike_bin[members], minlength=n_time)
    return evidence, count


def acausal_position_posterior(
    evidence: ArrayLike, transition: ArrayLike, initial: ArrayLike
) -> NDArray[np.float64]:
    """Smoothed posterior of position, summed over the two states, in float64.

    Parameters
    ----------
    evidence : ArrayLike, shape (n_time, n_bins)
        Log likelihood of position, the same for both states.
    transition : ArrayLike, shape (2 * n_bins, 2 * n_bins)
    initial : ArrayLike, shape (2 * n_bins,)

    Returns
    -------
    NDArray, shape (n_time, n_bins)
    """
    v = np.asarray(evidence, float)
    transition = np.asarray(transition, float)
    initial = np.asarray(initial, float)
    n_time, n_bins = v.shape
    likelihood = np.exp(v - v.max(axis=1, keepdims=True))
    likelihood = np.c_[likelihood, likelihood]
    filtered = np.empty_like(likelihood)
    predicted = np.empty_like(likelihood)
    p = initial / initial.sum()
    for i in range(n_time):
        predicted[i] = p
        q = p * likelihood[i]
        q /= q.sum()
        filtered[i] = q
        p = q @ transition
        p /= p.sum()
    s = filtered[-1].copy()
    out = np.empty((n_time, n_bins))
    out[-1] = s[:n_bins] + s[n_bins:]
    for i in range(n_time - 2, -1, -1):
        ratio = np.where(predicted[i + 1] > 0, s / np.maximum(predicted[i + 1], 1e-300), 0)
        s = filtered[i] * (transition @ ratio)
        s /= s.sum()
        out[i] = s[:n_bins] + s[n_bins:]
    return out


def decode_errors(
    posterior: ArrayLike,
    place_bin_centers: ArrayLike,
    animal: ArrayLike,
    scored: ArrayLike,
    loop_length: float,
) -> dict[str, float]:
    """Median distance around the loop from the animal to the posterior's peak, and two tail shares.

    Parameters
    ----------
    posterior : ArrayLike, shape (n_time, n_bins)
    place_bin_centers : ArrayLike, shape (n_bins,)
    animal : ArrayLike, shape (n_time,)
    scored : ArrayLike of bool, shape (n_time,)
    loop_length : float

    Returns
    -------
    dict
        ``median_cm``, ``within_20cm``, ``beyond_30cm`` over the scored bins.
    """
    decoded = np.asarray(place_bin_centers)[np.asarray(posterior).argmax(axis=1)]
    half = loop_length / 2
    error = (decoded - np.asarray(animal) + half) % loop_length - half
    distance = abs(error[np.asarray(scored, bool)])
    return {
        "median_cm": float(np.median(distance)),
        "within_20cm": float(np.mean(distance < 20)),
        "beyond_30cm": float(np.mean(distance > 30)),
    }


def sorted_unit_evidence(
    unit_fields: ArrayLike, unit_counts: ArrayLike, bin_seconds: float
) -> NDArray[np.float64]:
    """Poisson log likelihood of position of a set of sorted units, per time bin.

    Parameters
    ----------
    unit_fields : ArrayLike, shape (n_units, n_bins)
        Place fields, Hz.
    unit_counts : ArrayLike, shape (n_units, n_time)
        Spikes per time bin.
    bin_seconds : float

    Returns
    -------
    NDArray, shape (n_time, n_bins)
        ``sum_u n_u log rho_u(x) - rho_u(x) dt``, without the constant ``- log n_u!``.
    """
    fields = np.asarray(unit_fields, float)
    return np.asarray(unit_counts, float).T @ np.log(fields) - fields.sum(axis=0) / (
        1.0 / bin_seconds
    )


def information_by_depth(
    group_evidence_: ArrayLike,
    unit_fields: ArrayLike,
    unit_counts: ArrayLike,
    unit_depth_um: ArrayLike,
    transition: ArrayLike,
    initial: ArrayLike,
    place_bin_centers: ArrayLike,
    animal: ArrayLike,
    scored: ArrayLike,
    loop_length: float,
    bin_seconds: float = 0.002,
    bottom_um: float = 1000.0,
    top_um: float = 2200.0,
) -> dict[str, dict[str, float]]:
    """Decoding errors with parts of the shank left out, clusterless and sorted.

    Parameters
    ----------
    group_evidence_ : ArrayLike, shape (12, n_time, n_bins)
        :func:`group_evidence` of :func:`amplitude_depth_groups` with its default edges
        (``bottom_um``/``top_um`` the depth edges).
    unit_fields : ArrayLike, shape (n_units, n_bins)
    unit_counts : ArrayLike, shape (n_units, n_time)
    unit_depth_um : ArrayLike, shape (n_units,)
    transition, initial
        As :func:`acausal_position_posterior`.
    place_bin_centers, animal, scored, loop_length
        As :func:`decode_errors`.
    bin_seconds, bottom_um, top_um : float, optional

    Returns
    -------
    dict
        Decode name to :func:`decode_errors`: identity evidence of all spikes, without the bottom
        band, of the middle band only, the first two tempered x0.25, 100+ uV without the bottom, the
        bottom at weight 0.1; sorted units all, without the bottom, bottom only, middle only. A set
        with no units decodes from the transition model alone.
    """
    g = np.asarray(group_evidence_, float)

    def depth_band(j: int) -> NDArray:
        return g[j::3].sum(axis=0)

    every = g.sum(axis=0)
    no_bottom = depth_band(1) + depth_band(2)
    large = g[6:].sum(axis=0)
    clusterless = {
        "all": every,
        "leave out bottom": no_bottom,
        "middle only": depth_band(1),
        "all x0.25": 0.25 * every,
        "leave out bottom, x0.25": 0.25 * no_bottom,
        "100+ uV, leave out bottom": large - g[6::3].sum(axis=0),
        "bottom at weight 0.1": no_bottom + 0.1 * depth_band(0),
    }
    fields, counts = np.asarray(unit_fields, float), np.asarray(unit_counts)
    depth = np.asarray(unit_depth_um, float)
    units = {
        "sorted, all units": depth >= 0,
        "sorted, leave out bottom": depth >= bottom_um,
        "sorted, bottom only": depth < bottom_um,
        "sorted, middle only": (depth >= bottom_um) & (depth < top_um),
    }
    evidence = clusterless | {
        name: sorted_unit_evidence(fields[keep], counts[keep], bin_seconds)
        for name, keep in units.items()
    }
    return {
        name: decode_errors(
            acausal_position_posterior(v, transition, initial),
            place_bin_centers,
            animal,
            scored,
            loop_length,
        )
        for name, v in evidence.items()
    }


def map_agreement_by_depth(
    position_time: ArrayLike,
    position: ArrayLike,
    speed: ArrayLike,
    held_span: tuple[float, float],
    unit_spike_times: Sequence[ArrayLike],
    unit_depth_um: ArrayLike,
    depth_edges_um: Sequence[float] = UNIT_DEPTH_EDGES_UM,
    loop_length: float = 400.0,
    n_position_bins: int = 40,
    run_speed: float = 4.0,
    lap_jump_cm: float = 200.0,
    min_spikes: int = 300,
) -> list[dict[str, float]]:
    """Whether sorted units' maps repeat across training laps, per depth band of the units.

    Training samples are running samples outside ``[held_span[0], held_span[1]]``. Each unit's map is
    its spike count per ``loop_length / n_position_bins`` bin over occupancy, both smoothed around the
    loop by a Gaussian of one bin. A spike takes the first tracking sample at or after it.

    Parameters
    ----------
    position_time, position, speed : ArrayLike, shape (n_samples,)
    held_span : (float, float)
        Closed interval, seconds.
    unit_spike_times : sequence of ArrayLike
    unit_depth_um : ArrayLike, shape (n_units,)
    depth_edges_um : sequence of float, optional
        Band ``b`` is ``[edges[b], edges[b + 1])``.
    loop_length : float, optional
    n_position_bins : int, optional
    run_speed : float, optional
    lap_jump_cm : float, optional
        A lap ends where the position falls by more than this.
    min_spikes : int, optional
        Units with fewer training spikes are left out.

    Returns
    -------
    list of dict, one per depth band
        ``low_um``, ``high_um``, ``n_units``, and medians over its units of ``odd_even`` and
        ``first_second_half`` (correlations of the maps), ``lap_rate_cv`` (SD over mean of the lap
        rate, laps with more than 5 s) and ``bits_per_spike`` (Skaggs information of the map).
    """
    pt = np.asarray(position_time, float)
    x = np.asarray(position, float)
    speed = np.asarray(speed, float)
    lap = np.r_[0, np.cumsum(np.diff(x) < -lap_jump_cm)]
    training = (speed > run_speed) & ~((pt >= held_span[0]) & (pt <= held_span[1]))
    dt = np.median(np.diff(pt))
    place = np.clip((x / (loop_length / n_position_bins)).astype(int), 0, n_position_bins - 1)
    offset = np.abs(np.subtract.outer(range(n_position_bins), range(n_position_bins)))
    kernel = np.exp(-0.5 * np.minimum(offset, n_position_bins - offset) ** 2)
    laps = np.unique(lap[training])
    occupancy = np.zeros((lap.max() + 1, n_position_bins))
    np.add.at(occupancy, (lap[training], place[training]), dt)

    def smoothed_map(counts: NDArray, which: NDArray) -> NDArray:
        return (counts[which].sum(0) @ kernel) / np.maximum(occupancy[which].sum(0) @ kernel, 1e-3)

    edges = np.asarray(depth_edges_um, float)
    rows: list[list[tuple[float, ...]]] = [[] for _ in range(len(edges) - 1)]
    for spikes, depth in zip(unit_spike_times, np.asarray(unit_depth_um, float), strict=True):
        spikes = np.asarray(spikes, float)
        spikes = spikes[(spikes > pt[0]) & (spikes < pt[-1])]
        sample = np.clip(np.searchsorted(pt, spikes), 0, len(pt) - 1)
        sample = sample[training[sample]]
        counts = np.zeros((lap.max() + 1, n_position_bins))
        np.add.at(counts, (lap[sample], place[sample]), 1)
        if counts.sum() < min_spikes:
            continue
        band = np.digitize(depth, edges) - 1
        half = len(laps) // 2
        lap_rate = counts[laps].sum(1) / occupancy[laps].sum(1)
        lap_rate = lap_rate[occupancy[laps].sum(1) > 5]
        rate_map = smoothed_map(counts, laps)
        share = occupancy[laps].sum(0) / occupancy[laps].sum()
        q = rate_map / (share @ rate_map)
        rows[band].append(
            (
                np.corrcoef(smoothed_map(counts, laps[::2]), smoothed_map(counts, laps[1::2]))[
                    0, 1
                ],
                np.corrcoef(smoothed_map(counts, laps[:half]), smoothed_map(counts, laps[half:]))[
                    0, 1
                ],
                lap_rate.std() / lap_rate.mean(),
                (share * q * np.log2(np.maximum(q, 1e-9))).sum(),
            )
        )
    out = []
    for b, values in enumerate(rows):
        a = np.array(values, float).reshape(-1, 4)
        medians = np.median(a, axis=0) if len(a) else np.full(4, np.nan)
        out.append(
            {
                "low_um": float(edges[b]),
                "high_um": float(edges[b + 1]),
                "n_units": len(a),
                "odd_even": float(medians[0]),
                "first_second_half": float(medians[1]),
                "lap_rate_cv": float(medians[2]),
                "bits_per_spike": float(medians[3]),
            }
        )
    return out
