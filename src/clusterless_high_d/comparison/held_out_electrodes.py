"""Score a decoder by how well it predicts the spikes of electrodes it never saw.

Held-out information against a model's own flat changes meaning with the marks and the
threshold, and distance from the animal counts real sequences as errors. Here the target
is fixed instead:

- The electrodes (shanks) are split into two groups by :func:`alternate_electrodes`.
- One fitted model, the **judge**, restricted to the target group, gives the likelihood of
  that group's spikes at every state and position (:func:`build_target`).
- The **decoder**, any fitted model restricted to the other group, gives a posterior from
  its own spikes only (:func:`decode_electrodes`).
- A bin's score is ``log sum p_decoder(state, x) L_judge(state, x)``, minus the same for a
  reference decoder (:func:`score_decoder`). Use both directions and sum them.

Use a position-free decoder as reference (:func:`.scoring.frozen_flat`). It still sits in
the Local state at the tracked position most of the time, so a score is what a decoder
adds beyond the tracked position.

Parts of the score
------------------
``identity``
    Which target spikes fired, given how many. A rate change shared by every cell cancels
    out. Read it while the animal runs.
``rate_adjusted``
    Everything, with the judge's expected counts multiplied by a gain fitted on training
    bins from the decoder electrodes' own spike counts. Every decoder is then told the
    shared rate, and only position can separate them.
``full``, ``count``
    Everything and the spike count, unadjusted. Both mostly reward following the shared
    rate; do not choose between models by them.

Results can depend on the judge. Use at least two kinds.
"""

from __future__ import annotations

import copy
import json
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp

from clusterless_high_d.comparison.data import (
    DEFAULT_REGISTRY,
    ClusterlessRecording,
    HeldOutSplit,
    load_recording,
)
from clusterless_high_d.comparison.scoring import encoding_model, frozen_flat

PARTS = ("identity", "rate_adjusted", "full", "count")
CHUNK = 30_000  # decode bins per likelihood call
RATE_WINDOW = 12  # previous bins whose count also sets the gain


def alternate_electrodes(
    electrode_ids: Sequence[int], exclude: Sequence[int] = ()
) -> tuple[list[int], list[int]]:
    """Split electrodes into two groups, taking turns; ``exclude`` joins neither."""
    kept = [int(e) for e in electrode_ids if e not in set(exclude)]
    return kept[0::2], kept[1::2]


def _indices(recording: ClusterlessRecording, electrodes: Sequence[int]) -> list[int]:
    if recording.electrode_ids is None:
        raise ValueError(f"recording {recording.name!r} does not say which electrode is which")
    if missing := sorted(set(electrodes) - set(recording.electrode_ids)):
        raise ValueError(f"recording {recording.name!r} has no electrodes {missing}")
    return [recording.electrode_ids.index(e) for e in electrodes]


def electrode_rates(detector: Any) -> NDArray[np.float64]:
    """Expected rate of every electrode at every interior place bin, Hz."""
    encoding = encoding_model(detector)
    if "log_rate_maps" in encoding:
        rates = [np.exp(np.asarray(m, np.float64)).sum(axis=1) for m in encoding["log_rate_maps"]]
    elif encoding["algorithm"] == "clusterless_kde":
        from non_local_detector.likelihoods.common.kernel_density import (
            kde_log_densities,
            log_density_intensity,
        )

        environment = detector.environments_[0]
        interior = np.asarray(environment.is_track_interior_).ravel()
        centres = np.asarray(environment.place_bin_centers_)[interior]
        densities = kde_log_densities(encoding["gpi_models"], centres)
        rates = [
            np.exp(np.asarray(log_density_intensity(r, d, encoding["log_occupancy"]), np.float64))
            for r, d in zip(encoding["mean_rates"], densities, strict=True)
        ]
    else:
        raise ValueError(f"no per-electrode rates for {encoding['algorithm']}")
    out = np.stack(rates)
    total = np.asarray(encoding["summed_ground_process_intensity"], np.float64)
    if not np.allclose(out.sum(axis=0), total, rtol=1e-3):
        raise ValueError("the electrodes' rates do not add up to the model's total rate")
    return out


def restrict_to_electrodes(detector: Any, keep: Sequence[int]) -> Any:
    """Copy of a fitted detector that knows only the electrodes at indices ``keep``.

    The expected total rate is rebuilt from the kept electrodes, so their silence is
    weighed correctly and the others' silence not at all.
    """
    rates = electrode_rates(detector)
    out = copy.deepcopy(detector)
    encoding = encoding_model(out)
    for key, value in list(encoding.items()):
        if isinstance(value, list) and len(value) == len(rates):
            encoding[key] = [value[e] for e in keep]
    encoding["mean_rates"] = np.asarray(encoding["mean_rates"])[list(keep)]
    total = np.asarray(encoding["summed_ground_process_intensity"])
    encoding["summed_ground_process_intensity"] = rates[list(keep)].sum(axis=0).astype(total.dtype)
    out.mark_reference_ = [out.mark_reference_[e] for e in keep]
    return out


def _interior(detector: Any, values: NDArray) -> NDArray:
    """Columns of the state bins on the track."""
    inside = np.asarray(detector.state_space_.is_track_interior, bool)
    return values[:, inside] if values.shape[1] == inside.size else values


def _log_likelihood(
    detector: Any,
    recording: ClusterlessRecording,
    electrodes: Sequence[int],
    run: NDArray[np.intp],
    columns: slice = slice(None),
    silent: bool = False,
) -> NDArray[np.float64]:
    """Log likelihood of a restricted detector over a run of bins, by interior state bin.

    ``silent`` leaves the spikes out, which gives minus the expected count.
    """
    from non_local_detector.time_edges import time_edges_from_centers

    edges = np.asarray(time_edges_from_centers(recording.time[run]))
    out = []
    for start in range(0, len(run), CHUNK):
        bins = run[start : start + CHUNK]
        local_edges = edges[start : start + len(bins) + 1]
        times, marks = [], []
        for e in electrodes:
            first, last = np.searchsorted(recording.spike_times[e], local_edges[[0, -1]])
            last = first if silent else last
            times.append(recording.spike_times[e][first:last])
            marks.append(recording.marks[e][first:last])
        values = detector.compute_log_likelihood(
            recording.time[bins], recording.position[bins], times, marks, time_edges=local_edges
        )
        out.append(_interior(detector, np.asarray(values))[:, columns].copy())
    return np.concatenate(out).astype(np.float64)


def spike_counts(
    recording: ClusterlessRecording, split: HeldOutSplit, electrodes: Sequence[int]
) -> NDArray[np.float64]:
    """Spikes of some electrodes (indices) in every decode bin, shape (n_time,)."""
    bins = split.spike_bins(recording)
    n_time = recording.time.size
    return sum((np.bincount(bins[e], minlength=n_time) for e in electrodes), np.zeros(n_time))


def poisson_regression(
    design: NDArray, counts: NDArray, offset: NDArray, n_iterations: int = 50
) -> NDArray[np.float64]:
    """Coefficients of ``counts ~ Poisson(exp(design @ beta + offset))``.

    Column 0 is constant. The other coefficients have a standard normal prior: without
    it, a column whose bins hold no counts sends its coefficient to minus infinity.
    """
    prior = np.ones(design.shape[1])
    prior[0] = 0.0
    beta = np.zeros(design.shape[1])
    beta[0] = np.log(max(counts.mean(), 1e-9) / np.exp(offset).mean())
    for _ in range(n_iterations):
        mean = np.exp(design @ beta + offset)
        curvature = (design * mean[:, None]).T @ design + np.diag(prior)
        step = np.linalg.solve(curvature, design.T @ (counts - mean) - prior * beta)
        beta += step
        if np.abs(step).max() < 1e-8:
            return beta
    raise RuntimeError("the Poisson regression did not converge")


def shared_rate_gain(
    driver_counts: NDArray,
    target_counts: NDArray,
    expected_at_animal: NDArray,
    training: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Factor on the target's expected count, from the decoder electrodes' own counts.

    A Poisson regression, fitted on training bins, of the target's count on the driver's
    count in the bin (each value up to 10) and over the previous ``RATE_WINDOW`` bins (by
    training quintile), on top of the count expected at the animal's position.

    Parameters
    ----------
    driver_counts, target_counts, expected_at_animal : NDArray, shape (n_time,)
    training : NDArray[np.bool_], shape (n_time,)

    Returns
    -------
    gain : NDArray, shape (n_time,)
    """
    total = np.concatenate([[0.0], np.cumsum(driver_counts)])
    index = np.arange(driver_counts.size)
    recent = total[index] - total[np.maximum(index - RATE_WINDOW, 0)]
    quintiles = np.unique(np.quantile(recent[training], [0.2, 0.4, 0.6, 0.8]))
    now = np.minimum(driver_counts, 10)
    level = np.digitize(recent, quintiles)
    columns = [np.ones(index.size)]
    columns += [now == value for value in range(1, 11)]
    columns += [level == value for value in range(1, len(quintiles) + 1)]
    design = np.column_stack(columns).astype(float)
    beta = poisson_regression(
        design[training], target_counts[training], np.log(expected_at_animal[training])
    )
    return np.exp(design @ beta)


@dataclass(frozen=True)
class Target:
    """The judge's likelihood of the target electrodes' spikes in one fold's held-out bins.

    Attributes
    ----------
    fold : tuple
        ``(fold, n_folds, scheme)``.
    decoder_electrodes, target_electrodes : list of int
        Electrode ids of the two groups.
    bins : NDArray[np.intp], shape (n_held,)
    time, running : NDArray, shape (n_held,)
    identity : NDArray, shape (n_held, n_state_bins)
        Log likelihood of the marks given the number of spikes.
    expected : NDArray, shape (n_held, n_state_bins)
        Expected number of spikes.
    n_spikes, gain : NDArray, shape (n_held,)
    layout : tuple of NDArray
        State index of every column, shape (n_state_bins,), and the interior place bin
        centres, shape (n_bins, n_position_dims). A decoder must have the same.
    """

    fold: tuple[int, int, str]
    decoder_electrodes: list[int]
    target_electrodes: list[int]
    bins: NDArray[np.intp]
    time: NDArray[np.float64]
    running: NDArray[np.bool_]
    identity: NDArray[np.float32]
    expected: NDArray[np.float32]
    n_spikes: NDArray[np.float64]
    gain: NDArray[np.float64]
    layout: tuple[NDArray[np.intp], NDArray[np.float64]]

    def log_likelihood(self, part: str, rows: slice) -> NDArray[np.float64]:
        """One of :data:`PARTS` for some held-out bins."""
        identity = self.identity[rows].astype(np.float64)
        if part == "identity":
            return identity
        expected = self.expected[rows].astype(np.float64)
        if part == "rate_adjusted":
            expected = expected * self.gain[rows, None]
        count = self.n_spikes[rows, None] * np.log(expected) - expected
        return count if part == "count" else identity + count


def _layout(detector: Any) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """State index of every interior state bin, and the interior place bin centres."""
    space = detector.state_space_
    inside = np.asarray(space.is_track_interior, bool)
    environment = detector.environments_[0]
    interior = np.asarray(environment.is_track_interior_).ravel()
    centres = np.asarray(environment.place_bin_centers_, float)[interior]
    return np.asarray(space.state_ind)[inside], centres


def _same_layout(a: tuple[NDArray, NDArray], b: tuple[NDArray, NDArray]) -> bool:
    return all(x.shape == y.shape and np.allclose(x, y) for x, y in zip(a, b, strict=True))


def _fold(split: HeldOutSplit) -> tuple[int, int, str]:
    return split.fold, split.n_folds, split.scheme


def build_target(
    judge: Any,
    recording: ClusterlessRecording,
    split: HeldOutSplit,
    decoder_electrodes: Sequence[int],
    target_electrodes: Sequence[int],
    rate_recording: ClusterlessRecording | None = None,
    run_speed: float = 4.0,
) -> Target:
    """Evaluate a judge on the target electrodes' held-out spikes.

    Parameters
    ----------
    judge : NonLocalClusterlessDetector
        Fitted on the fold's training bins of ``recording``.
    recording : ClusterlessRecording
        The judge's data. Its spikes on the target electrodes are the target.
    split : HeldOutSplit
    decoder_electrodes, target_electrodes : sequence of int
        Electrode ids; no electrode may be in both.
    rate_recording : ClusterlessRecording, optional
        Whose spikes on the decoder electrodes measure the shared rate. Use one recording
        for every decoder compared, so that their target is the same. By default
        ``recording``.
    run_speed : float, optional
        cm/s above which a bin counts as running.
    """
    if shared := sorted(set(decoder_electrodes) & set(target_electrodes)):
        raise ValueError(f"electrodes {shared} are in both groups")
    rate_recording = recording if rate_recording is None else rate_recording
    if not np.array_equal(rate_recording.time, recording.time):
        raise ValueError("the two recordings are not on the same decode grid")
    target = _indices(recording, target_electrodes)
    restricted = restrict_to_electrodes(judge, target)
    held = np.flatnonzero(split.is_held)

    def held_out(silent: bool) -> NDArray[np.float64]:
        return np.concatenate(
            [
                _log_likelihood(restricted, recording, target, run, silent=silent)[
                    split.is_held[run]
                ]
                for run in split.runs
            ]
        )

    expected, total = -held_out(silent=True), held_out(silent=False)
    n_spikes = spike_counts(recording, split, target)
    count = n_spikes[held, None] * np.log(expected) - expected
    at_animal = -_log_likelihood(
        restricted, recording, target, np.arange(recording.time.size), slice(0, 1), silent=True
    )[:, 0]
    gain = shared_rate_gain(
        spike_counts(rate_recording, split, _indices(rate_recording, decoder_electrodes)),
        n_spikes,
        at_animal,
        split.is_training,
    )
    return Target(
        fold=_fold(split),
        decoder_electrodes=list(decoder_electrodes),
        target_electrodes=list(target_electrodes),
        bins=held,
        time=recording.time[held],
        running=recording.speed[held] > run_speed,
        identity=(total - count).astype(np.float32),
        expected=expected.astype(np.float32),
        n_spikes=n_spikes[held],
        gain=gain[held],
        layout=_layout(judge),
    )


def decode_electrodes(
    detector: Any, recording: ClusterlessRecording, split: HeldOutSplit, electrodes: Sequence[int]
) -> NDArray[np.float32]:
    """Acausal posterior from some electrodes (ids) only, shape (n_held, n_state_bins)."""
    from non_local_detector.time_edges import time_edges_from_centers

    keep = _indices(recording, electrodes)
    restricted = restrict_to_electrodes(detector, keep)
    posterior = []
    for run in split.runs:
        times, marks = split.run_spikes(recording, run)
        result = restricted.predict(
            [times[e] for e in keep],
            [marks[e] for e in keep],
            time_edges=time_edges_from_centers(recording.time[run]),
            position=recording.position[run],
            position_time=recording.time[run],
            is_missing=split.missing(run),
        )
        values = np.asarray(result["acausal_posterior"].values, np.float32)
        posterior.append(_interior(restricted, values)[split.is_held[run]])
    return np.concatenate(posterior)


def predictive_log_score(
    target: Target, posterior: NDArray, part: str, batch: int = 8192
) -> NDArray[np.float64]:
    """``log sum p(state, x) L(state, x)`` of every held-out bin, shape (n_held,)."""
    out = np.empty(len(target.bins))
    for start in range(0, len(out), batch):
        rows = slice(start, start + batch)
        with np.errstate(divide="ignore"):
            log_posterior = np.log(posterior[rows].astype(np.float64))
        out[rows] = logsumexp(log_posterior + target.log_likelihood(part, rows), axis=1)
    return out


def score_decoder(
    target: Target,
    detector: Any,
    recording: ClusterlessRecording,
    split: HeldOutSplit,
    parts: Sequence[str] = PARTS,
) -> dict[str, NDArray[np.float64]]:
    """Predictive log score of a decoder in every held-out bin, for each part.

    The decoder is restricted to the target's ``decoder_electrodes``. It must have been
    fitted on the same fold, with features computed electrode by electrode: features that
    pool electrodes would let it see the target.
    """
    if _fold(split) != target.fold:
        raise ValueError(f"the decoder's fold {_fold(split)} is not the target's {target.fold}")
    if not np.array_equal(recording.time[split.is_held], target.time):
        raise ValueError("the decoder's recording is not on the target's decode grid")
    if not _same_layout(_layout(detector), target.layout):
        raise ValueError("the decoder's states or place bins differ from the judge's")
    posterior = decode_electrodes(detector, recording, split, target.decoder_electrodes)
    return {part: predictive_log_score(target, posterior, part) for part in parts}


def rate_per_second(
    values: NDArray,
    time: NDArray,
    bin_seconds: float,
    block_seconds: float = 10.0,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Sum of per-bin values per second of those bins, with a 95% block-bootstrap interval."""
    block = np.floor((time - time.min()) / block_seconds).astype(int)
    n_blocks = block.max() + 1
    total = np.bincount(block, weights=values, minlength=n_blocks)
    seconds = np.bincount(block, minlength=n_blocks) * bin_seconds
    draw = np.random.default_rng(seed).integers(0, n_blocks, (n_resamples, n_blocks))
    resampled = total[draw].sum(axis=1) / seconds[draw].sum(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return {
        "per_second": float(total.sum() / seconds.sum()),
        "low": float(low),
        "high": float(high),
    }


def load_run(run_dir: str | Path) -> tuple[Any, ClusterlessRecording, HeldOutSplit]:
    """Fitted detector, recording and split of a harness run made with ``save_model``."""
    run_dir = Path(run_dir)
    record = json.loads((run_dir / "result.json").read_text())
    job = record["job"]
    recording = load_recording(
        job["dataset"], job["registry"] or DEFAULT_REGISTRY, fold=job["fold"]
    )
    recorded = record["provenance"]["dataset"]["fingerprint"]
    if recording.fingerprint() != recorded:
        raise ValueError(f"{run_dir}: the data changed since this model was fitted")
    with open(run_dir / "model.pkl", "rb") as handle:
        detector = pickle.load(handle)
    split = HeldOutSplit.from_recording(recording, job["fold"], job["n_folds"], job["scheme"])
    return detector, recording, split


def score_runs(
    judge_dir: str | Path,
    decoder_dirs: Sequence[str | Path],
    rate_dataset: str | None = None,
    exclude: Sequence[int] = (),
) -> dict[str, Any]:
    """Score harness runs against one judge, both directions summed.

    The reference (score 0) is the judge's own position-free copy.

    Parameters
    ----------
    judge_dir : path
        Run whose component-mixture model judges; its spikes are the target.
    decoder_dirs : sequence of path
        Runs of the same fold. Their marks must be computed electrode by electrode.
    rate_dataset : str, optional
        Dataset, in the judge's registry, whose spikes measure the shared rate. Use the
        same one for every table that will be compared. By default the judge's.
    exclude : sequence of int, optional
        Electrode ids left out of both groups, such as ones sharing a shank with others.
    """
    judge, recording, split = load_run(judge_dir)
    job = json.loads((Path(judge_dir) / "result.json").read_text())["job"]
    registry = job["registry"] or DEFAULT_REGISTRY
    rate_recording = recording
    if rate_dataset:
        rate_recording = load_recording(rate_dataset, registry, fold=job["fold"])
    groups = alternate_electrodes(recording.electrode_ids or [], exclude)
    flat = frozen_flat(judge, recording, split)
    targets = [
        build_target(judge, recording, split, *pair, rate_recording=rate_recording)
        for pair in (groups, groups[::-1])
    ]
    reference = [score_decoder(t, flat, recording, split) for t in targets]
    masks = {"all": np.ones(len(targets[0].bins), bool), "running": targets[0].running}
    scores = {}
    for directory in decoder_dirs:
        fitted = load_run(directory)
        per_direction = [score_decoder(t, *fitted) for t in targets]
        scores[str(directory)] = {
            f"{part}_{name}": rate_per_second(
                sum(s[part] - r[part] for s, r in zip(per_direction, reference, strict=True))[mask],
                targets[0].time[mask],
                split.bin_seconds,
            )
            for part in PARTS
            for name, mask in masks.items()
            if mask.any()
        }
    return {
        "judge": str(judge_dir),
        "reference": "the judge's position-free copy",
        "units": "nats per second, both directions summed",
        "fold": list(_fold(split)),
        "groups": groups,
        "excluded": list(exclude),
        "rate_dataset": rate_dataset or job["dataset"],
        "seconds": {name: float(m.sum() * split.bin_seconds) for name, m in masks.items()},
        "scores": scores,
    }
