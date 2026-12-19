"""The planted spikes of a simulated recording, and which detections and planted spikes are near each other.

Every comparison of detections with the planted truth uses one neighbourhood, :func:`near_pairs`: two events are
near when the second's time lies in a window around the first's and their depths differ by at most a radius,
``TRUTH_RADIUS_UM`` by default (the 100 um radius ``unit_match_by_channel.py`` matches units' detections with). A
planted spike's depth is its unit's peak-contact depth; a detection's is its peak contact's. Pooling planted spikes
over the whole probe instead would let a detection be claimed by, or a spike be called crowded by, a neuron
millimetres away.

:func:`read_planted` reads every planted unit of the NWB, sorted (``units``) and unsorted
(``processing/ground_truth/unsorted_units``); :func:`pair_detections_to_planted` gives each planted spike its own
detection; :func:`isolated_spikes` says which planted spikes have no other one near.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

TRUTH_RADIUS_UM = 100.0
UNIT_TABLES = {"sorted": "units", "unsorted": "processing/ground_truth/unsorted_units"}


@dataclass(frozen=True)
class PlantedSpikes:
    """Every planted spike, in time order, with its unit.

    Attributes
    ----------
    time : NDArray, shape (n_spikes,)
        Seconds, simulated clock, sorted.
    unit : NDArray of int, shape (n_spikes,)
        Index into the unit arrays of the spike's unit.
    unit_id : NDArray of int, shape (n_units,)
        Id of each unit in its NWB table.
    unit_kind : NDArray of str, shape (n_units,)
        ``"sorted"`` or ``"unsorted"``.
    unit_depth_um : NDArray, shape (n_units,)
        Hardware depth of each unit's peak contact.
    """

    time: NDArray[np.float64]
    unit: NDArray[np.intp]
    unit_id: NDArray[np.int64]
    unit_kind: NDArray[np.str_]
    unit_depth_um: NDArray[np.float64]

    @property
    def depth_um(self) -> NDArray[np.float64]:
        """Each spike's unit's peak-contact depth, shape (n_spikes,)."""
        return self.unit_depth_um[self.unit]

    @property
    def is_sorted(self) -> NDArray[np.bool_]:
        """Whether each spike's unit is a sorted unit, shape (n_spikes,)."""
        return self.unit_kind[self.unit] == "sorted"


def planted_spikes(
    spike_times: list[ArrayLike],
    unit_id: ArrayLike,
    unit_kind: ArrayLike,
    unit_depth_um: ArrayLike,
) -> PlantedSpikes:
    """Pool units' spike trains into one time-ordered :class:`PlantedSpikes`.

    Parameters
    ----------
    spike_times : list of ArrayLike, each shape (n_spikes_u,)
        Seconds, one array per unit.
    unit_id : ArrayLike of int, shape (n_units,)
    unit_kind : ArrayLike of str, shape (n_units,)
    unit_depth_um : ArrayLike, shape (n_units,)
    """
    trains = [np.asarray(s, float) for s in spike_times]
    time = np.concatenate(trains) if trains else np.zeros(0)
    unit = np.repeat(np.arange(len(trains)), [len(s) for s in trains])
    order = np.argsort(time, kind="stable")
    return PlantedSpikes(
        time=time[order],
        unit=unit[order],
        unit_id=np.asarray(unit_id, np.int64),
        unit_kind=np.asarray(unit_kind, str),
        unit_depth_um=np.asarray(unit_depth_um, float),
    )


def read_planted(nwb: Path) -> PlantedSpikes:
    """Every planted unit of a simulated NWB file, sorted and unsorted, with its target peak depth.

    Reads ``spike_times`` and the ``peak_y_um`` column of ``units`` and, when the file has it,
    ``processing/ground_truth/unsorted_units`` (``nwb.write_simulated_nwb`` writes both).
    """
    import h5py

    trains, ids, kinds, depths = [], [], [], []
    with h5py.File(nwb, "r") as f:
        for kind, table in UNIT_TABLES.items():
            if table not in f:
                continue
            stop = f[f"{table}/spike_times_index"][:].astype(int)
            flat = f[f"{table}/spike_times"][:]
            trains += np.split(flat, stop[:-1]) if len(stop) else []
            ids += list(f[f"{table}/id"][:])
            depths += list(f[f"{table}/peak_y_um"][:])
            kinds += [kind] * len(stop)
    return planted_spikes(trains, ids, kinds, depths)


def near_pairs(
    a_time: ArrayLike,
    a_depth_um: ArrayLike,
    b_time: ArrayLike,
    b_depth_um: ArrayLike,
    window_s: tuple[float, float],
    radius_um: float = TRUTH_RADIUS_UM,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Every pair of an event of ``a`` and one of ``b`` that are near each other.

    ``b[j]`` is near ``a[i]`` when ``window_s[0] <= b_time[j] - a_time[i] <= window_s[1]`` and
    ``|b_depth_um[j] - a_depth_um[i]| <= radius_um``. Passing the same events as ``a`` and ``b`` pairs each event
    with itself too.

    Parameters
    ----------
    a_time, a_depth_um : ArrayLike, shape (n_a,)
    b_time, b_depth_um : ArrayLike, shape (n_b,)
        Seconds and um; neither needs to be sorted.
    window_s : (float, float)
    radius_um : float, optional

    Returns
    -------
    a_index, b_index : NDArray of int, shape (n_pairs,)
        Ordered by ``a_index``, then by ``b_time``.
    """
    a_time, a_depth = np.asarray(a_time, float), np.asarray(a_depth_um, float)
    b_time, b_depth = np.asarray(b_time, float), np.asarray(b_depth_um, float)
    order = np.argsort(b_time, kind="stable")
    sorted_b = b_time[order]
    lo = np.searchsorted(sorted_b, a_time + window_s[0], side="left")
    hi = np.searchsorted(sorted_b, a_time + window_s[1], side="right")
    n = np.maximum(hi - lo, 0)
    a_index = np.repeat(np.arange(len(a_time)), n)
    b_index = order[np.arange(n.sum()) - np.repeat(np.cumsum(n) - n - lo, n)]
    near = np.abs(b_depth[b_index] - a_depth[a_index]) <= radius_um
    return a_index[near], b_index[near]


def pair_detections_to_planted(
    detection_time: ArrayLike,
    detection_depth_um: ArrayLike,
    planted_time: ArrayLike,
    planted_depth_um: ArrayLike,
    tolerance_s: float,
    radius_um: float = TRUTH_RADIUS_UM,
) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
    """Which planted spike each detection is the own detection of, and which detections are near one.

    Each planted spike claims one detection among those within ``tolerance_s`` and ``radius_um``
    (:func:`near_pairs`): the one whose peak contact is nearest its unit's peak depth, and of those the nearest
    in time. A planted spike so accounts for at most one detection. When several claim the same detection, it
    is given to the claimant nearest in depth, then in time (the earlier on a tie). A detection near a planted
    spike that no planted spike claims is a second detection of it.

    Parameters
    ----------
    detection_time, detection_depth_um : ArrayLike, shape (n_detections,)
        Seconds; peak-contact depth, um.
    planted_time, planted_depth_um : ArrayLike, shape (n_planted,)
        Seconds; the unit's peak-contact depth, um (:attr:`PlantedSpikes.depth_um`).
    tolerance_s : float
    radius_um : float, optional

    Returns
    -------
    claimed_by : NDArray of int, shape (n_detections,)
        Index into the planted arrays of the spike whose own detection this is, or -1.
    near_planted : NDArray of bool, shape (n_detections,)
        A planted spike lies within ``tolerance_s`` and ``radius_um``; implied by ``claimed_by >= 0``.
    """
    detection_time = np.asarray(detection_time, float)
    planted_time = np.asarray(planted_time, float)
    p, d = near_pairs(
        planted_time,
        planted_depth_um,
        detection_time,
        detection_depth_um,
        (-tolerance_s, tolerance_s),
        radius_um,
    )
    near_planted = np.zeros(len(detection_time), bool)
    near_planted[d] = True
    dy = np.abs(np.asarray(detection_depth_um, float)[d] - np.asarray(planted_depth_um, float)[p])
    dt = np.abs(detection_time[d] - planted_time[p])
    # each planted spike's choice: first of its group by depth, then time
    order = np.lexsort((dt, dy, p))
    first = order[np.r_[True, p[order][1:] != p[order][:-1]]] if len(order) else order
    # each claimed detection's claimant: first of its group by depth, time, then planted index
    order = first[np.lexsort((p[first], dt[first], dy[first], d[first]))]
    winner = order[np.r_[True, d[order][1:] != d[order][:-1]]] if len(order) else order
    claimed_by = np.full(len(detection_time), -1, np.intp)
    claimed_by[d[winner]] = p[winner]
    return claimed_by, near_planted


def isolated_spikes(
    planted_time: ArrayLike,
    planted_depth_um: ArrayLike,
    within_s: float,
    radius_um: float = TRUTH_RADIUS_UM,
) -> NDArray[np.bool_]:
    """Which planted spikes have no other planted spike within ``within_s`` and ``radius_um``.

    Parameters
    ----------
    planted_time, planted_depth_um : ArrayLike, shape (n_planted,)

    Returns
    -------
    NDArray of bool, shape (n_planted,)
    """
    a, b = near_pairs(
        planted_time,
        planted_depth_um,
        planted_time,
        planted_depth_um,
        (-within_s, within_s),
        radius_um,
    )
    return np.bincount(a[a != b], minlength=len(np.asarray(planted_time))) == 0
