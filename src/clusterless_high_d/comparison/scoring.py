"""Held-out scoring of a candidate likelihood against its own position-free reference.

Primary score
-------------
Held-out marginal log likelihood of the full detector minus that of the same
model with its position dependence removed, in nats per second of held-out time
(``information_per_second``) and per held-out spike (``information_per_spike``).
The detector is fit on the training bins of a fold and predicts each contiguous
held-out run separately; the marginal log likelihoods of the runs are summed.

The reference is chosen by construction (see
:mod:`clusterless_high_d.comparison.candidates`):

- component-mixture encodings (mark GLM, probe, flow) are scored against the
  **frozen-mark flat**: a copy of the fitted model whose every component's rate
  map is replaced by its mean over the training trajectory. Model and reference
  then share the mark density exactly, so the difference is position
  information only. (A refit flat of the probe mixture re-learns its marks
  without position and inflated one RS58 fold by about 57 nats/s.)
- the KDE is scored against its refit with ``position_std=1e4`` (same kernels).
- the mark GLM also gets its refit flat (``log_rate_prior_std=1e-3``) as a
  cross-check; its mixture is fit before any rate map, so the two agree up to
  the prior (0.17 nats/s on RS58 fold 1).

Supporting, descriptive outputs: Local-state information (model minus reference
Local-state log likelihood), bits per spike, HPD coverage, running MAP error,
non-local fraction while running, state occupancy, fit/predict seconds, peak
device memory and the encoding's EM diagnostics.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from clusterless_high_d.comparison.candidates import Candidate, build_detector
from clusterless_high_d.comparison.data import ClusterlessRecording, HeldOutSplit
from clusterless_high_d.comparison.metrics import HeldOutMetrics, bits_per_spike, peak_device_bytes

logger = logging.getLogger(__name__)

TRAJECTORY_STRIDE = 5  # every 5th training bin (10 ms at 2 ms bins) for trajectory means


def to_jsonable(value: Any) -> Any:
    """Recursively convert NumPy/JAX scalars and arrays to JSON types."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def encoding_model(detector: Any) -> dict[str, Any]:
    """The detector's single encoding model (one environment, one encoding group)."""
    models = list(detector.encoding_model_.values())
    if len(models) != 1:
        raise ValueError(f"expected one encoding model, found {len(models)}")
    return models[0]


@dataclass
class HeldOutPrediction:
    """Held-out scores of one fitted detector, summed over the runs of a fold.

    Attributes
    ----------
    marginal_log_likelihood : float
        Sum over runs of the HMM marginal log likelihood.
    local_log_likelihood : float
        Sum over held-out bins of the Local state's log likelihood.
    predict_seconds : float
    metrics : dict
        :meth:`HeldOutMetrics.summary` (only when requested).
    state_occupancy : dict
        Mean acausal probability of each state over held-out bins.
    """

    marginal_log_likelihood: float
    local_log_likelihood: float
    predict_seconds: float
    metrics: dict[str, float] = field(default_factory=dict)
    state_occupancy: dict[str, float] = field(default_factory=dict)


def predict_held_out(
    detector: Any,
    recording: ClusterlessRecording,
    split: HeldOutSplit,
    *,
    with_metrics: bool = False,
    spike_selection: list[bool] | None = None,
) -> HeldOutPrediction:
    """Predict every held-out run of a fold with a fitted detector.

    Parameters
    ----------
    detector : NonLocalClusterlessDetector
        Fitted on the fold's training bins.
    recording : ClusterlessRecording
    split : HeldOutSplit
    with_metrics : bool, optional
        Also accumulate :class:`HeldOutMetrics` and state occupancy.
    spike_selection : list of bool, optional
        Per electrode, whether its held-out spikes are passed (False passes an
        empty spike train). By default every electrode's spikes are passed.

    Returns
    -------
    HeldOutPrediction
    """
    from non_local_detector.time_edges import time_edges_from_centers

    metrics = HeldOutMetrics(detector.environments_[0]) if with_metrics else None
    marginal, local, seconds = 0.0, 0.0, 0.0
    occupancy_sum, names = None, None
    for run in split.runs:
        spike_times, marks = split.run_spikes(recording, run)
        if spike_selection is not None:
            spike_times = [
                s if keep else s[:0] for s, keep in zip(spike_times, spike_selection, strict=True)
            ]
            marks = [m if keep else m[:0] for m, keep in zip(marks, spike_selection, strict=True)]
        start = time.perf_counter()
        result = detector.predict(
            spike_times,
            marks,
            time_edges=time_edges_from_centers(recording.time[run]),
            position=recording.position[run],
            position_time=recording.time[run],
            is_missing=split.missing(run),
            return_outputs="log_likelihood",
        )
        seconds += time.perf_counter() - start
        marginal += float(np.ravel(result.attrs["marginal_log_likelihoods"])[-1])
        is_local = result["state"].values == "Local"
        local += float(np.sum(result["log_likelihood"].values[:, is_local], dtype=np.float64))
        if metrics is not None:
            observed = split.is_held[run]
            # without a speed, a missing bin is not a running bin
            speed = np.where(observed, recording.speed[run], np.nan)
            metrics.add(result, recording.position[run], speed)
            probabilities = result["acausal_state_probabilities"]
            names = [str(s) for s in probabilities["states"].values]
            run_sum = np.asarray(probabilities.values, np.float64)[observed].sum(axis=0)
            occupancy_sum = run_sum if occupancy_sum is None else occupancy_sum + run_sum
        del result
    prediction = HeldOutPrediction(marginal, local, seconds)
    if metrics is not None:
        prediction.metrics = metrics.summary()
        n_held = int(split.is_held.sum())
        prediction.state_occupancy = dict(
            zip(names, (occupancy_sum / n_held).tolist(), strict=True)
        )
    return prediction


def _trajectory_design(
    encoding: dict[str, Any], recording: ClusterlessRecording, times: NDArray[np.float64]
) -> Any:
    """Rate-map spline design matrix at the animal's position at ``times``."""
    import jax.numpy as jnp
    from non_local_detector.likelihoods.common import get_position_at_time, snap_off_track_positions
    from non_local_detector.likelihoods.sorted_spikes_glm import make_spline_predict_matrix

    environment = encoding["environment"]
    position = snap_off_track_positions(
        get_position_at_time(recording.time, recording.position, times, environment), environment
    )
    return jnp.asarray(
        make_spline_predict_matrix(encoding["emission_design_info"], position), dtype=jnp.float32
    )


def training_trajectory_times(
    recording: ClusterlessRecording, split: HeldOutSplit, stride: int = TRAJECTORY_STRIDE
) -> NDArray[np.float64]:
    """Bin centres of every ``stride``-th training bin, for trajectory means."""
    return recording.time[np.flatnonzero(split.is_training)[::stride]]


def component_trajectory_rates(
    encoding: dict[str, Any], design: Any
) -> list[NDArray[np.float64] | None]:
    """Per electrode, each component's rate averaged over the design's rows, shape (K,)."""
    import jax.numpy as jnp
    from non_local_detector.likelihoods.sorted_spikes_glm import glm_rates

    rates: list[NDArray[np.float64] | None] = []
    for coefficients in encoding["rate_coefficients"]:
        if coefficients is None or np.size(coefficients) == 0:
            rates.append(None)
            continue
        values = glm_rates(design, jnp.asarray(coefficients, dtype=jnp.float32))
        rates.append(np.asarray(values, float).mean(axis=0))
    return rates


def constant_coefficients(
    encoding: dict[str, Any], design: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Coefficients of the rate-map basis that give 1 at every position, shape (n_columns,)."""
    if type(encoding["emission_design_info"]).__name__ == "EigenmodeBasis":
        # Column 0 is the intercept. Least squares is not unique here when the trajectory
        # leaves some modes undetermined, and is then wrong away from the trajectory.
        return np.eye(design.shape[1])[0]
    coefficients, *_ = np.linalg.lstsq(design, np.ones(design.shape[0]), rcond=None)
    residual = np.abs(design @ coefficients - 1.0).max()
    if residual >= 1e-4:
        raise ValueError(f"spline basis does not span constants (residual {residual:.3g})")
    return coefficients


def frozen_flat(
    detector: Any,
    recording: ClusterlessRecording,
    split: HeldOutSplit,
    stride: int = TRAJECTORY_STRIDE,
) -> Any:
    """Position-free copy of a fitted component-mixture model with its mark model frozen.

    Each component's rate map is replaced by its mean rate ``c_k`` over the
    training trajectory (every ``stride``-th training bin), in the rate
    coefficients (constant through the spline basis), the interior log-rate maps
    and the summed ground intensity. The copy differs from the model only in
    position dependence.

    Parameters
    ----------
    detector : NonLocalClusterlessDetector
        Fitted mark GLM, probe-mixture or flow-mixture detector.
    recording : ClusterlessRecording
    split : HeldOutSplit
    stride : int, optional

    Returns
    -------
    NonLocalClusterlessDetector
        A deep copy; ``detector`` is not modified.

    Raises
    ------
    ValueError
        If the rate-map spline basis cannot represent a constant.
    """
    flat = copy.deepcopy(detector)
    encoding = encoding_model(flat)
    design = _trajectory_design(
        encoding, recording, training_trajectory_times(recording, split, stride)
    )
    ones_coefficients = constant_coefficients(encoding, np.asarray(design, float))
    total = 0.0
    for electrode, rate in enumerate(component_trajectory_rates(encoding, design)):
        if rate is None:
            continue
        encoding["rate_coefficients"][electrode] = (
            np.log(rate)[:, None] * ones_coefficients[None, :]
        )
        old_map = np.asarray(encoding["log_rate_maps"][electrode])
        encoding["log_rate_maps"][electrode] = (
            np.broadcast_to(np.log(rate)[None, :], old_map.shape).astype(old_map.dtype).copy()
        )
        total += float(rate.sum())
    old_total = np.asarray(encoding["summed_ground_process_intensity"])
    encoding["summed_ground_process_intensity"] = np.full_like(old_total, total)
    return flat


class ReferenceCache:
    """Refit-reference scores shared across processes through a directory.

    One JSON file per key, written atomically (``os.replace``), so concurrent
    writers on different hosts at worst compute the same value twice. The key
    must name everything the value depends on; :func:`refit_reference_key`
    builds it from the data fingerprint, fold, reference candidate and the
    package tree digest.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.directory / (hashlib.sha256(key.encode()).hexdigest() + ".json")

    def get(self, key: str) -> dict[str, Any] | None:
        """Stored value of ``key``, or None."""
        path = self._path(key)
        if not path.exists():
            return None
        stored = json.loads(path.read_text())
        if stored["key"] != key:
            raise ValueError(f"reference cache collision at {path}")
        return stored["value"]

    def put(self, key: str, value: dict[str, Any]) -> None:
        """Store ``value`` under ``key``."""
        path = self._path(key)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"key": key, "value": value}))
        os.replace(tmp, path)


def refit_reference_key(
    candidate: Candidate, recording_fingerprint: str, split: HeldOutSplit, package_digest: str
) -> str:
    """Cache key of a refit reference (includes the JAX matmul precision in effect)."""
    import jax

    return json.dumps(
        {
            "data": recording_fingerprint,
            "matmul_precision": str(jax.config.jax_default_matmul_precision),
            "fold": [split.fold, split.n_folds, split.scheme],
            "reference": candidate.refit_flat().canonical,
            "package": package_digest,
        },
        sort_keys=True,
    )


def fit_detector(
    candidate: Candidate, recording: ClusterlessRecording, split: HeldOutSplit
) -> tuple[Any, float]:
    """Build and fit a candidate on the fold's training bins; returns (detector, seconds)."""
    detector = build_detector(candidate, recording)
    start = time.perf_counter()
    detector.fit(
        recording.time,
        recording.position,
        recording.spike_times,
        recording.marks,
        is_training=split.is_training,
    )
    return detector, time.perf_counter() - start


def _reference_scores(
    prediction: HeldOutPrediction, model: HeldOutPrediction, split: HeldOutSplit, n_held_spikes: int
) -> dict[str, float]:
    return {
        "marginal_log_likelihood": prediction.marginal_log_likelihood,
        "local_log_likelihood": prediction.local_log_likelihood,
        "information_per_second": (
            model.marginal_log_likelihood - prediction.marginal_log_likelihood
        )
        / split.held_seconds,
        "information_per_spike": (
            model.marginal_log_likelihood - prediction.marginal_log_likelihood
        )
        / max(n_held_spikes, 1),
        "local_information_per_second": (
            model.local_log_likelihood - prediction.local_log_likelihood
        )
        / split.held_seconds,
        "bits_per_spike": bits_per_spike(
            model.local_log_likelihood, prediction.local_log_likelihood, n_held_spikes
        ),
    }


@dataclass
class FoldScore:
    """Result of :func:`score_fold`: the JSON record plus the fitted models.

    Attributes
    ----------
    record : dict
        JSON-able result (see :func:`score_fold`).
    detector : NonLocalClusterlessDetector
    reference_detectors : dict
        ``{reference kind: detector}`` for references computed in this call
        (a cached refit reference has no detector).
    """

    record: dict[str, Any]
    detector: Any
    reference_detectors: dict[str, Any]


def score_fold(
    candidate: Candidate,
    recording: ClusterlessRecording,
    split: HeldOutSplit,
    *,
    references: tuple[str, ...] | None = None,
    detector: Any = None,
    reference_cache: ReferenceCache | None = None,
    package_digest: str = "",
    recording_fingerprint: str | None = None,
) -> FoldScore:
    """Fit (or take) a candidate's detector, predict the held-out runs, score against references.

    Parameters
    ----------
    candidate : Candidate
    recording : ClusterlessRecording
    split : HeldOutSplit
    references : tuple of str, optional
        Reference kinds to compute; the first is the primary. By default every
        reference the family allows, default first (mark GLM: frozen then refit).
    detector : NonLocalClusterlessDetector, optional
        An already fitted detector for this candidate and fold (skips the fit).
    reference_cache : ReferenceCache, optional
        Shares refit-reference scores across runs.
    package_digest : str, optional
        Identifies the ``non_local_detector`` build in the cache key.
    recording_fingerprint : str, optional
        :meth:`ClusterlessRecording.fingerprint`, computed if needed and not given.

    Returns
    -------
    FoldScore

    Raises
    ------
    ValueError
        If a requested reference is not allowed for the candidate's family.
    """
    allowed = candidate.spec.references
    references = allowed if references is None else tuple(references)
    if not references:
        raise ValueError("at least one reference is needed")
    if bad := [r for r in references if r not in allowed]:
        raise ValueError(
            f"{candidate.text}: reference(s) {bad} not allowed for family {candidate.family!r} "
            f"(allowed: {list(allowed)}); a refit flat of a model that learns its marks with "
            "position does not share the model's mark density"
        )
    fit_seconds = None
    if detector is None:
        logger.info("fitting %s", candidate.text)
        detector, fit_seconds = fit_detector(candidate, recording, split)
        logger.info("fit %.0f s", fit_seconds)
    n_held_spikes = split.n_held_spikes(recording)
    model = predict_held_out(detector, recording, split, with_metrics=True)
    peak_bytes = peak_device_bytes()
    logger.info(
        "model held-out marginal %.1f/s, Local %.1f/s (predict %.0f s)",
        model.marginal_log_likelihood / split.held_seconds,
        model.local_log_likelihood / split.held_seconds,
        model.predict_seconds,
    )

    scores: dict[str, dict[str, float]] = {}
    reference_detectors: dict[str, Any] = {}
    for kind in references:
        start = time.perf_counter()
        if kind == "frozen":
            reference_detectors["frozen"] = frozen_flat(detector, recording, split)
            prediction = predict_held_out(reference_detectors["frozen"], recording, split)
            scores[kind] = _reference_scores(prediction, model, split, n_held_spikes)
        else:
            flat = candidate.refit_flat()
            cached = key = None
            if reference_cache is not None:
                fingerprint = recording_fingerprint or recording.fingerprint()
                key = refit_reference_key(candidate, fingerprint, split, package_digest)
                cached = reference_cache.get(key)
            if cached is not None:
                prediction = HeldOutPrediction(
                    cached["marginal_log_likelihood"], cached["local_log_likelihood"], 0.0
                )
                logger.info("refit reference from cache")
            else:
                reference_detectors["refit"], flat_fit_seconds = fit_detector(
                    flat, recording, split
                )
                prediction = predict_held_out(reference_detectors["refit"], recording, split)
                if reference_cache is not None:
                    reference_cache.put(
                        key,
                        {
                            "marginal_log_likelihood": prediction.marginal_log_likelihood,
                            "local_log_likelihood": prediction.local_log_likelihood,
                            "fit_seconds": flat_fit_seconds,
                            "candidate": flat.canonical,
                        },
                    )
            scores[kind] = _reference_scores(prediction, model, split, n_held_spikes)
            scores[kind]["candidate"] = flat.canonical
            scores[kind]["from_cache"] = cached is not None
        scores[kind]["seconds"] = time.perf_counter() - start
        logger.info(
            "%s reference: information %.2f nats/s", kind, scores[kind]["information_per_second"]
        )

    primary = references[0]
    encoding = encoding_model(detector)
    record: dict[str, Any] = {
        "candidate": candidate.to_json(),
        "fold": split.fold,
        "n_folds": split.n_folds,
        "scheme": split.scheme,
        "n_runs": len(split.runs),
        "held_seconds": split.held_seconds,
        "training_seconds": split.training_seconds,
        "n_held_spikes": n_held_spikes,
        "primary_reference": primary,
        "information_per_second": scores[primary]["information_per_second"],
        "information_per_spike": scores[primary]["information_per_spike"],
        "local_information_per_second": scores[primary]["local_information_per_second"],
        "bits_per_spike": scores[primary]["bits_per_spike"],
        "references": scores,
        "marginal_log_likelihood": model.marginal_log_likelihood,
        "local_log_likelihood": model.local_log_likelihood,
        **{k: v for k, v in model.metrics.items() if k != "local_log_likelihood"},
        "state_occupancy": model.state_occupancy,
        "fit_seconds": fit_seconds,
        "predict_seconds": model.predict_seconds,
        "peak_device_bytes": peak_bytes,
        "em_diagnostics": to_jsonable(encoding.get("em_diagnostics")),
    }
    if "frozen" in scores and "refit" in scores:
        record["frozen_minus_refit_information_per_second"] = (
            scores["frozen"]["information_per_second"] - scores["refit"]["information_per_second"]
        )
    if candidate.spec.is_component_mixture:
        record["n_components"] = [
            0 if m is None else int(m.n_components) for m in encoding["mark_mixtures"]
        ]
    return FoldScore(to_jsonable(record), detector, reference_detectors)
