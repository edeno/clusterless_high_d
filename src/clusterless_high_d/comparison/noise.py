"""Channel noise covariance of clusterless marks, measured from the recording traces.

Clusterless amplitude marks (Spyglass ``_get_peak_amplitude`` with
``estimate_peak_time=False``) are the filtered, referenced trace of every channel
at the detected spike sample. Their noise model is therefore the single-sample
channel covariance of the same traces away from spikes:

1. :func:`mark_alignment` checks that assumption on a sample of spikes: the trace
   at the spike's sample (offset 0) must reproduce the stored marks (correlation
   1, ratio 1), and neighbouring offsets must not.
2. :func:`noise_covariance` draws random windows of trace inside the session span
   and the sort's valid intervals, drops samples within ``exclusion_seconds`` of
   any detected spike, and takes the covariance of a random subset.

:func:`spyglass_sort_group_noise` runs both for one sort group from Spyglass
(read-only; the recording's analysis file must already exist). Ported from the
November ``rs58_noise_cov.py``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def nearest_index(sorted_times: NDArray, times: NDArray) -> NDArray[np.intp]:
    """Index of the nearest element of ``sorted_times`` (increasing) for each of ``times``."""
    k = np.clip(np.searchsorted(sorted_times, times), 1, len(sorted_times) - 1)
    return np.where(
        np.abs(sorted_times[k - 1] - times) <= np.abs(sorted_times[k] - times), k - 1, k
    )


def mark_alignment(
    traces: Any,
    trace_times: NDArray,
    spike_times: NDArray,
    marks: NDArray,
    offsets: Iterable[int] = range(-3, 4),
) -> dict[str, Any]:
    """Compare traces around each spike's sample with its stored marks.

    Parameters
    ----------
    traces : array_like, shape (n_samples, n_channels)
        Filtered traces in mark units (an ``h5py`` dataset works).
    trace_times : NDArray, shape (n_samples,)
    spike_times : NDArray, shape (n_check,)
        Times of the spikes to check.
    marks : NDArray, shape (n_check, n_channels)
        Their stored marks.
    offsets : iterable of int, optional
        Sample offsets from the spike's nearest sample, by default -3..3.

    Returns
    -------
    dict
        ``by_offset`` : {offset: {"corr", "median_ratio", "max_abs_diff"}};
        ``best_offset`` : the offset of highest correlation (0 when aligned);
        ``max_time_mismatch_s`` : largest |trace time - spike time|.
    """
    offsets = list(offsets)
    lo, hi = min(offsets), max(offsets)
    sample = nearest_index(trace_times, spike_times)
    window = np.stack([np.asarray(traces[k + lo : k + hi + 1]) for k in sample])  # (n, w, C)
    marks = np.asarray(marks, float)
    nonzero = np.abs(marks) > 1e-9
    by_offset = {}
    for offset in offsets:
        x = window[:, offset - lo].astype(float)
        by_offset[int(offset)] = {
            "corr": float(np.corrcoef(x.ravel(), marks.ravel())[0, 1]),
            "median_ratio": float(np.median(x[nonzero] / marks[nonzero])),
            "max_abs_diff": float(np.max(np.abs(x - marks))),
        }
    return {
        "by_offset": by_offset,
        "best_offset": max(by_offset, key=lambda o: by_offset[o]["corr"]),
        "max_time_mismatch_s": float(np.max(np.abs(trace_times[sample] - spike_times))),
    }


def noise_covariance(
    traces: Any,
    trace_times: NDArray,
    all_spike_times: NDArray,
    valid_intervals: ArrayLike,
    time_range: tuple[float, float],
    rng: np.random.Generator,
    n_windows: int = 400,
    window: int = 1500,
    n_samples: int = 50_000,
    exclusion_seconds: float = 0.003,
) -> tuple[NDArray[np.float64], dict[str, float]]:
    """Single-sample channel covariance of the traces away from spikes.

    Parameters
    ----------
    traces : array_like, shape (n_trace_samples, n_channels)
    trace_times : NDArray, shape (n_trace_samples,)
    all_spike_times : NDArray, shape (n_detected,)
        Every detected spike of the stream (before any coincidence filter), sorted.
    valid_intervals : array_like, shape (n_intervals, 2)
        The sort's artifact-free intervals.
    time_range : (float, float)
        Session span to sample from.
    rng : np.random.Generator
    n_windows, window : int, optional
        Number of random windows and their length in samples.
    n_samples : int, optional
        Noise samples drawn (without replacement) from the kept window samples.
    exclusion_seconds : float, optional
        Samples this close to a detected spike are dropped.

    Returns
    -------
    covariance : NDArray, shape (n_channels, n_channels)
    report : dict
        Sampling counts and summary statistics of the estimate.
    """
    valid_intervals = np.asarray(valid_intervals, float).reshape(-1, 2)
    lo = int(np.searchsorted(trace_times, time_range[0]))
    hi = int(np.searchsorted(trace_times, time_range[1])) - window
    starts = np.sort(rng.integers(lo, hi, n_windows))
    times = np.concatenate([trace_times[s : s + window] for s in starts])
    values = np.concatenate([np.asarray(traces[s : s + window]) for s in starts])
    inside = np.zeros(len(times), bool)
    for a, b in valid_intervals:
        inside |= (times >= a) & (times <= b)
    distance = np.abs(all_spike_times[nearest_index(all_spike_times, times)] - times)
    keep = inside & (distance > exclusion_seconds)
    pick = rng.choice(np.flatnonzero(keep), min(n_samples, int(keep.sum())), replace=False)
    samples = values[pick].astype(np.float64)
    covariance = np.cov(samples, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance)
    sd = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(sd, sd)
    report = {
        "n_window_samples": int(len(times)),
        "frac_in_valid": float(inside.mean()),
        "frac_kept": float(keep.mean()),
        "n_samples": int(len(pick)),
        "noise_mean_abs_max": float(np.abs(samples.mean(0)).max()),
        "median_noise_std": float(np.median(sd)),
        "min_noise_std": float(sd.min()),
        "max_noise_std": float(sd.max()),
        "eig_min": float(eigenvalues[0]),
        "eig_max": float(eigenvalues[-1]),
        "cond": float(eigenvalues[-1] / eigenvalues[0]),
        "mean_offdiag_corr": float(correlation[~np.eye(len(correlation), dtype=bool)].mean()),
    }
    return covariance, report


def spyglass_sort_group_noise(
    *,
    nwb_file_name: str,
    waveform_features_group_name: str,
    sort_group_id: int,
    spike_times: NDArray,
    marks: NDArray,
    time_range: tuple[float, float],
    channel_ids: list[int] | None = None,
    seed: int = 0,
    n_check: int = 500,
    **noise_options: Any,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Measure one sort group's mark noise covariance from Spyglass (read-only).

    Parameters
    ----------
    nwb_file_name : str
    waveform_features_group_name : str
        ``UnitWaveformFeaturesGroup`` whose marks are being modelled.
    sort_group_id : int
    spike_times : NDArray, shape (n_spikes,)
        The stream's (cached, filtered) spike times.
    marks : NDArray, shape (n_spikes, n_channels)
        Their marks.
    time_range : (float, float)
    channel_ids : list of int, optional
        Expected channel order of the mark columns (checked against the recording).
    seed : int, optional
        The RNG is seeded with ``seed + sort_group_id``.
    n_check : int, optional
        Spikes in the alignment check.
    **noise_options
        Passed to :func:`noise_covariance`.

    Returns
    -------
    covariance : NDArray, shape (n_channels, n_channels)
    report : dict
        Alignment check, sampling report and stream counts.

    Raises
    ------
    FileNotFoundError
        If the recording's analysis file is missing (fetching it would write it).
    """
    import os

    import datajoint as dj
    import h5py
    import spikeinterface.extractors as se
    from spyglass.common import AnalysisNwbfile, IntervalList

    from clusterless_high_d.data_loaders.spikes import _read_waveform_features_from_nwb

    features = dj.VirtualModule("wf", "decoding_waveform_features")
    clusterless = dj.VirtualModule("cl", "decoding_clusterless_v1")
    merge = dj.VirtualModule("ssm", "spikesorting_merge")
    sorting = dj.VirtualModule("srt", "spikesorting_v1_sorting")
    recording = dj.VirtualModule("rec", "spikesorting_v1_recording")
    rng = np.random.default_rng(seed + sort_group_id)

    units = (
        clusterless.UnitWaveformFeaturesGroup.UnitFeatures
        & {
            "nwb_file_name": nwb_file_name,
            "waveform_features_group_name": waveform_features_group_name,
        }
    ).fetch(as_dict=True)
    hits = []
    for unit in units:
        sorting_id = (
            merge.SpikeSortingOutput.CurationV1 & {"merge_id": unit["spikesorting_merge_id"]}
        ).fetch1("sorting_id")
        selection = (sorting.SpikeSortingSelection & {"sorting_id": sorting_id}).fetch1()
        group = (
            recording.SpikeSortingRecordingSelection & {"recording_id": selection["recording_id"]}
        ).fetch1("sort_group_id")
        if int(group) == sort_group_id:
            hits.append((unit, selection))
    if len(hits) != 1:
        raise ValueError(f"sort group {sort_group_id}: {len(hits)} feature entries, expected 1")
    unit, selection = hits[0]
    feature_row = (
        features.UnitWaveformFeatures
        & {
            "spikesorting_merge_id": unit["spikesorting_merge_id"],
            "features_param_name": unit["features_param_name"],
        }
    ).fetch1()
    detected, _ = _read_waveform_features_from_nwb(
        feature_row["analysis_file_name"], feature_row["object_id"]
    )
    all_spikes = np.sort(np.concatenate(detected))
    valid = np.asarray(
        (
            IntervalList
            & {
                "nwb_file_name": nwb_file_name,
                "interval_list_name": selection["interval_list_name"],
            }
        ).fetch1("valid_times"),
        float,
    ).reshape(-1, 2)
    analysis_file = (
        recording.SpikeSortingRecording & {"recording_id": selection["recording_id"]}
    ).fetch1("analysis_file_name")
    path = AnalysisNwbfile.get_abs_path(analysis_file)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing; regenerating it would write to the database")
    extractor = se.read_nwb_recording(path, load_time_vector=True)
    recorded_channels = [int(c) for c in extractor.get_channel_ids()]
    if channel_ids is not None and recorded_channels != list(channel_ids):
        raise ValueError(f"recording channels {recorded_channels} != expected {list(channel_ids)}")
    if len(recorded_channels) != marks.shape[1]:
        raise ValueError(f"{len(recorded_channels)} channels != {marks.shape[1]} mark columns")
    if not (
        np.all(extractor.get_channel_gains() == 1) and np.all(extractor.get_channel_offsets() == 0)
    ):
        raise ValueError("traces are not stored in mark units (gain 1, offset 0)")
    with h5py.File(path, "r") as handle:
        series = handle["acquisition/ProcessedElectricalSeries"]
        traces, trace_times = series["data"], series["timestamps"][:]
        middle = len(trace_times) // 2
        if not np.allclose(
            extractor.get_traces(start_frame=middle, end_frame=middle + 5, return_scaled=True),
            traces[middle : middle + 5],
            rtol=1e-6,
        ):
            raise ValueError("h5 traces differ from spikeinterface traces")
        check = np.sort(rng.choice(len(spike_times), min(n_check, len(spike_times)), replace=False))
        alignment = mark_alignment(traces, trace_times, spike_times[check], marks[check])
        covariance, sampling = noise_covariance(
            traces, trace_times, all_spikes, valid, time_range, rng, **noise_options
        )
    report = {
        "sort_group": sort_group_id,
        "recording_id": str(selection["recording_id"]),
        "n_channels": int(marks.shape[1]),
        "n_spikes_kept": int(len(spike_times)),
        "n_spikes_all": int(len(all_spikes)),
        "alignment": alignment,
        **sampling,
        "median_abs_mark": float(np.median(np.abs(marks))),
        "median_abs_mark_peak": float(np.median(np.abs(marks).max(1))),
        "spikes_outside_valid": int(
            np.sum(
                ~np.any(
                    (all_spikes[:, None] >= valid[:, 0]) & (all_spikes[:, None] <= valid[:, 1]), 1
                )
            )
        ),
    }
    return covariance, report
