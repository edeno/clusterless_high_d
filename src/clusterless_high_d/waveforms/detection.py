"""Threshold detection and clip extraction from filtered voltage.

Voltage is read through a callable ``read_traces(start, stop)`` returning samples
``start..stop-1`` as ``(stop - start, n_contacts)``, so a recording never has to fit
in memory.

A spike is a negative peak below ``-threshold`` that is the smallest value within
``radius_um`` and ``sweep`` samples: the rule of SpikeInterface 0.99.1
``detect_peaks(method="locally_exclusive")``, which Spyglass's
``clusterless_thresholder`` runs. Every such peak is kept. Spyglass keeps one peak
per sample and sort group, which on a long shank treated as one group would discard
simultaneous spikes of distant cells.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

ReadTraces = Callable[[int, int], NDArray]


def contact_distances(locations: ArrayLike) -> NDArray[np.float64]:
    """Distance between every pair of contacts, um, shape (n_contacts, n_contacts)."""
    locations = np.asarray(locations, float)
    return np.linalg.norm(locations[:, None] - locations[None], axis=2)


def locally_exclusive_peaks(
    traces: NDArray, locations: ArrayLike, threshold: float, radius_um: float, sweep: int
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Negative peaks among rows ``[sweep, n_samples - sweep)`` of ``traces``.

    Parameters
    ----------
    traces : NDArray, shape (n_samples, n_contacts)
    locations : array_like, shape (n_contacts, 2)
        Contact coordinates, um.
    threshold : float
        Positive; a peak is below ``-threshold``.
    radius_um : float
        Contacts strictly closer than this compete with each other.
    sweep : int
        Samples on either side that compete with a peak.

    Returns
    -------
    sample, contact : NDArray[np.intp], each shape (n_peaks,)
        Row of ``traces`` and contact of every peak. A tie goes to the earlier
        sample; two contacts tied at one sample both count.
    """
    near = contact_distances(locations) < radius_um
    sample, contact = np.nonzero(traces[sweep : traces.shape[0] - sweep] < -threshold)
    sample = sample + sweep
    value = traces[sample, contact]
    is_peak = np.ones(sample.size, bool)
    for offset in range(-sweep, sweep + 1):
        other = traces[sample + offset]
        wins = value[:, None] < other if offset < 0 else value[:, None] <= other
        is_peak &= np.all(wins | ~near[contact], axis=1)
    return sample[is_peak], contact[is_peak]


def detect_spikes(
    read_traces: ReadTraces,
    n_samples: int,
    locations: ArrayLike,
    threshold: float = 60.0,
    radius_um: float = 100.0,
    sweep: int = 3,
    chunk: int = 60_000,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Every locally exclusive peak of a recording, read in chunks.

    Chunks overlap by ``sweep`` samples, so the result does not depend on ``chunk``;
    samples beyond the ends of the recording count as zero.

    Returns
    -------
    sample, contact : NDArray[np.intp], each shape (n_spikes,)
        Ordered by sample, then contact.
    """
    samples, contacts = [], []
    for start in range(0, n_samples, chunk):
        stop = min(start + chunk, n_samples)
        low, high = max(start - sweep, 0), min(stop + sweep, n_samples)
        padding = (sweep - (start - low), sweep - (high - stop))
        traces = np.pad(read_traces(low, high), (padding, (0, 0)))
        sample, contact = locally_exclusive_peaks(traces, locations, threshold, radius_um, sweep)
        samples.append(sample - sweep + start)
        contacts.append(contact)
    return np.concatenate(samples), np.concatenate(contacts)


def extract_clips(
    read_traces: ReadTraces, sample: NDArray[np.intp], clip_length: int = 28, centre: int = 14
) -> NDArray[np.float32]:
    """Voltage around each spike, shape (n_spikes, clip_length, n_contacts).

    ``sample`` must be sorted; the spike's own sample is at index ``centre``. Reads the
    span from the first to the last spike at once: call it on one stretch at a time.
    """
    if sample[0] < centre:
        raise ValueError(f"the first spike, at sample {sample[0]}, has no full clip")
    low = int(sample[0]) - centre
    high = int(sample[-1]) - centre + clip_length
    traces = np.asarray(read_traces(low, high), np.float32)
    if traces.shape[0] != high - low:
        raise ValueError(f"the last spike, at sample {sample[-1]}, has no full clip")
    return traces[(np.asarray(sample) - centre - low)[:, None] + np.arange(clip_length)]


def mask_distant_contacts(
    values: NDArray, contact: NDArray[np.intp], locations: ArrayLike, radius_um: float
) -> NDArray:
    """Copy of ``values`` (n_spikes, ..., n_contacts) with far contacts set to zero.

    Far means more than ``radius_um`` from the spike's peak contact.
    """
    near = contact_distances(locations)[contact] <= radius_um
    return values * near.reshape(len(near), *(1,) * (values.ndim - 2), -1)
