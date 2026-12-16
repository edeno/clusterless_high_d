"""Add overlapping spikes to recorded clips, to test how features cope with them.

The recorded spikes, their times and their number stay as they are; only their clips
change. Added spikes get random times, so they carry no position information, unlike
the overlapping spikes of a real recording.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from clusterless_high_d.waveforms.detection import contact_distances


def shares_clip(
    sample: NDArray[np.intp], clip_length: int = 28, centre: int = 14
) -> NDArray[np.bool_]:
    """Whether another spike peaks inside each spike's clip. ``sample`` is sorted."""
    after = np.searchsorted(sample, sample + clip_length - centre - 1, side="right")
    before = np.searchsorted(sample, sample - centre, side="left")
    return after - before > 1


def added_rate(current_share: float, target_share: float, clip_length: int = 28) -> float:
    """Poisson rate of added spikes, per sample, that raises the share of shared clips.

    Spikes that :func:`add_spikes_to_clips` leaves out as merged are not allowed for, so
    the share reached is a little below the target; check it.
    """
    if not 0 <= current_share <= target_share < 1:
        raise ValueError(f"need 0 <= current ({current_share}) <= target ({target_share}) < 1")
    return float(np.log((1 - current_share) / (1 - target_share)) / clip_length)


def add_spikes_to_clips(
    clips: NDArray[np.float32],
    sample: NDArray[np.intp],
    added_sample: NDArray[np.intp],
    added_waveforms: NDArray,
    added_label: NDArray[np.intp],
    added_scale: NDArray,
    locations: ArrayLike,
    centre: int = 14,
    merge_samples: int = 3,
    merge_radius_um: float = 100.0,
    batch: int = 50_000,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Clips with every added spike that reaches into them summed in.

    An added spike within ``merge_samples`` and ``merge_radius_um`` of a recorded one is
    left out of that spike's clip: the detector would have seen one spike, not two.

    Parameters
    ----------
    clips : NDArray, shape (n_spikes, clip_length, n_contacts)
    sample : NDArray[np.intp], shape (n_spikes,)
    added_sample : NDArray[np.intp], shape (n_added,)
        Sorted.
    added_waveforms : NDArray, shape (n_waveforms, clip_length, n_contacts)
        Use averages over spikes. Single recorded clips would also add their noise.
    added_label : NDArray[np.intp], shape (n_added,)
        Row of ``added_waveforms`` of each added spike.
    added_scale : NDArray, shape (n_added,)
    locations : array_like, shape (n_contacts, 2)
    centre, merge_samples, batch : int, optional
    merge_radius_um : float, optional

    Returns
    -------
    clips : NDArray, shape (n_spikes, clip_length, n_contacts)
        A new array.
    has_added : NDArray[np.bool_], shape (n_spikes,)
        Whether an added spike peaks inside the clip.
    """
    if np.any(np.diff(added_sample) < 0):
        raise ValueError("added_sample must be sorted")
    out = np.array(clips, np.float32)
    n_spikes, clip_length, _ = out.shape
    distance = contact_distances(locations)
    peak = out[:, centre].argmin(axis=1)
    added_peak = added_waveforms[:, centre].argmin(axis=1)[added_label]
    first = np.searchsorted(added_sample, sample - clip_length + 1, side="left")
    last = np.searchsorted(added_sample, sample + clip_length - 1, side="right")
    count = last - first
    spike = np.repeat(np.arange(n_spikes), count)
    added = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    added += np.repeat(first, count)
    lag = added_sample[added] - sample[spike]
    merged = (np.abs(lag) <= merge_samples) & (
        distance[added_peak[added], peak[spike]] <= merge_radius_um
    )
    spike, added, lag = spike[~merged], added[~merged], lag[~merged]
    for shift in np.unique(lag):
        pairs = np.flatnonzero(lag == shift)
        low, high = max(0, shift), min(clip_length, clip_length + shift)
        for start in range(0, pairs.size, batch):
            pair = pairs[start : start + batch]
            shape = added_waveforms[added_label[added[pair]], low - shift : high - shift]
            values = added_scale[added[pair]][:, None, None] * shape
            np.add.at(out, (spike[pair], slice(low, high)), values)
    inside = (lag >= -centre) & (lag < clip_length - centre)
    return out, np.bincount(spike[inside], minlength=n_spikes) > 0
