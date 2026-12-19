"""The likelihood of binned spikes under the planted place fields, the best a decoder could do with known units."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def oracle_log_likelihood(
    fields: ArrayLike,
    spike_times: list[NDArray],
    time_edges: ArrayLike,
    bin_centers_cm: ArrayLike,
    grid_cm: float = 1.0,
) -> NDArray[np.float64]:
    """Poisson log likelihood of each time bin's spike counts at each place bin, from the true fields.

    The fields are the target rates written to ``fields.npz``. The generator drew spikes at ``rho / (1 - rho
    tau)`` and then removed those within its 2 ms refractory period ``tau``, which brings the rate back to
    ``rho`` (exactly for a constant rate, to first order for a field), so the stored rates are the planted
    spikes' rates. Terms that do not depend on position (``log n!``) are left out.

    Parameters
    ----------
    fields : array_like, shape (n_units, n_grid)
        Rate, Hz, in ``n_grid`` bins of ``grid_cm`` around a loop of length ``n_grid * grid_cm``; bin ``i`` is
        centred at ``(i + 0.5) * grid_cm``. Must be positive.
    spike_times : list of NDArray, each shape (n_spikes_u,)
        One array per unit, seconds. A bin holds ``[edge_i, edge_i+1)``.
    time_edges : array_like, shape (n_time + 1,)
        Seconds; bins may differ in width.
    bin_centers_cm : array_like, shape (n_bins,)
        Places to evaluate at; fields are interpolated linearly onto them, wrapping around the loop.
    grid_cm : float, optional
        Width of the field grid's bins.

    Returns
    -------
    NDArray, shape (n_time, n_bins)
        ``sum_u n_u log(rho_u dt) - rho_u dt`` for each time bin of width ``dt``.
    """
    fields = np.asarray(fields, float)
    time_edges = np.asarray(time_edges, float)
    if len(spike_times) != fields.shape[0]:
        raise ValueError(f"{len(spike_times)} spike trains for {fields.shape[0]} fields")
    if not np.all(fields > 0):
        raise ValueError("fields must be positive")
    length = fields.shape[1] * grid_cm
    grid = (np.arange(fields.shape[1]) + 0.5) * grid_cm
    centers = np.asarray(bin_centers_cm, float)
    rate = np.stack(
        [np.interp(centers, grid, f, period=length) for f in fields]
    )  # (n_units, n_bins)

    width = np.diff(time_edges)  # (n_time,)
    counts = np.stack(
        [np.diff(np.searchsorted(np.sort(s), time_edges, side="left")) for s in spike_times]
    )
    # counts (n_units, n_time); log(rate * width) = log rate + log width
    log_rate = np.log(rate)
    return (
        counts.T @ log_rate
        + counts.sum(axis=0)[:, None] * np.log(width)[:, None]
        - width[:, None] * rate.sum(axis=0)[None, :]
    )
