"""Space-time noise covariance of waveform clips on a shank with many contacts.

:func:`clusterless_high_d.comparison.noise.noise_covariance` drops every sample near
any spike of the sort group. On a shank of hundreds of contacts some contact is always
spiking and nothing would be left, so here quietness is judged contact by contact.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from clusterless_high_d.waveforms.detection import ReadTraces, contact_distances


def space_time_noise_covariance(
    read_traces: ReadTraces,
    n_samples: int,
    locations: ArrayLike,
    spike_sample: NDArray[np.intp],
    spike_contact: NDArray[np.intp],
    rng: np.random.Generator,
    clip_length: int = 28,
    radius_um: float = 100.0,
    guard: int = 60,
    n_windows: int = 90,
    window: int = 30_000,
) -> NDArray[np.float64]:
    """Noise covariance of a flattened clip, from samples where a contact is quiet.

    A contact is quiet at a sample when no spike peaks within ``radius_um`` of it and
    ``guard`` samples. The noise is taken as stationary: the covariance of contacts
    ``i`` and ``j`` at two clip samples depends only on the lag between them.

    Parameters
    ----------
    read_traces : callable
        ``read_traces(start, stop)`` -> (stop - start, n_contacts).
    n_samples : int
    locations : array_like, shape (n_contacts, 2)
    spike_sample, spike_contact : NDArray[np.intp], each shape (n_spikes,)
        Every detected spike, sorted by sample.
    rng : np.random.Generator
        Draws ``n_windows`` different stretches of ``window`` samples.
    clip_length, guard, n_windows, window : int, optional
    radius_um : float, optional

    Returns
    -------
    covariance : NDArray, shape (clip_length * n_contacts, clip_length * n_contacts)
        Index ``t * n_contacts + c`` is contact ``c`` at clip sample ``t``. An estimate
        pair by pair, so it can have small negative eigenvalues.
    """
    near = contact_distances(locations) < radius_um
    n_contacts = near.shape[0]
    products = np.zeros((clip_length, n_contacts, n_contacts))
    counts = np.zeros_like(products)
    total, n_quiet = np.zeros(n_contacts), np.zeros(n_contacts)
    for start in np.sort(rng.choice(n_samples // window, n_windows, replace=False)) * window:
        first, last = np.searchsorted(spike_sample, [start - guard, start + window + guard])
        local = spike_sample[first:last] - start
        neighbours = near[spike_contact[first:last]].astype(np.int32)
        busy = np.zeros((window + 1, n_contacts), np.int32)
        np.add.at(busy, np.clip(local - guard, 0, window), neighbours)
        np.add.at(busy, np.clip(local + guard + 1, 0, window), -neighbours)
        quiet = (np.cumsum(busy, axis=0)[:window] == 0).astype(np.float32)
        traces = np.asarray(read_traces(start, start + window), np.float32) * quiet
        total += traces.sum(axis=0)
        n_quiet += quiet.sum(axis=0)
        for lag in range(clip_length):
            products[lag] += traces[: window - lag].T @ traces[lag:]
            counts[lag] += quiet[: window - lag].T @ quiet[lag:]
    if counts.min() == 0:
        raise ValueError("a pair of contacts is never quiet together; use more windows")
    mean = total / n_quiet
    lagged = products / counts - np.outer(mean, mean)
    blocks = [
        [lagged[j - i] if j >= i else lagged[i - j].T for j in range(clip_length)]
        for i in range(clip_length)
    ]
    covariance = np.block(blocks)
    return (covariance + covariance.T) / 2


def clip_window(covariance: NDArray, n_contacts: int, start: int, stop: int) -> NDArray:
    """Covariance of clip samples ``start..stop-1`` only.

    One sample at the clip centre gives the noise of amplitude marks.
    """
    keep = slice(start * n_contacts, stop * n_contacts)
    return covariance[keep, keep]


def raise_correlation_eigenvalues(covariance: NDArray, floor: float = 0.02) -> NDArray:
    """Positive-definite copy: correlation eigenvalues below ``floor`` are raised to it."""
    sd = np.sqrt(np.diag(covariance))
    values, vectors = np.linalg.eigh(covariance / np.outer(sd, sd))
    raised = (vectors * np.maximum(values, floor)) @ vectors.T * np.outer(sd, sd)
    return (raised + raised.T) / 2
