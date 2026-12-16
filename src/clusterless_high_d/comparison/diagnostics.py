"""Diagnostics of a fitted clusterless detector on a held-out fold.

per_electrode_local_split
    Held-out Local-state log likelihood split by electrode, by predicting with one
    electrode's spikes at a time. Exactly additive: the Local log likelihood is a
    sum over electrodes of spike terms plus one shared no-spike term.
decompose_information
    For component-mixture encodings: the Local-state information of each electrode
    split into unit-identity information (what marks say about position beyond the
    electrode's summed rate) and multiunit information (the summed rate's position
    dependence), by evaluating three nested intensities.
mark_density_difference
    Held-out mark log density under two fitted mixtures (e.g. a model and its refit
    flat): any difference is mark-model difference, not position information.
marginal_pit_calibration
    Per-channel one-dimensional marginal log score and PIT uniformity (KS distance)
    of a Gaussian or probe mark mixture on held-out marks.
within_unit_structure
    Whether a component's peak-channel amplitude changes with firing history
    (bursts) or with where it fires (in-field core).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp
from scipy.stats import norm

from clusterless_high_d.comparison.data import ClusterlessRecording, HeldOutSplit
from clusterless_high_d.comparison.scoring import (
    TRAJECTORY_STRIDE,
    _trajectory_design,
    encoding_model,
    predict_held_out,
    training_trajectory_times,
)

MARK_BLOCK = 20_000  # spikes per mark-density block


def per_electrode_local_split(
    detector: Any, recording: ClusterlessRecording, split: HeldOutSplit
) -> NDArray[np.float64]:
    """Held-out Local-state log likelihood split by electrode.

    Parameters
    ----------
    detector : NonLocalClusterlessDetector
        Fitted on the fold's training bins.
    recording : ClusterlessRecording
    split : HeldOutSplit

    Returns
    -------
    split_ll : NDArray, shape (n_electrodes + 2,)
        Each electrode's spike term (Local LL predicting with only that
        electrode's spikes minus Local LL predicting with none), then the shared
        no-spike term (Local LL with no spikes), then the full Local LL (all
        spikes). ``split_ll[:-1].sum() == split_ll[-1]`` up to float32 rounding.
    """
    n = recording.n_electrodes

    def local(selection: list[bool]) -> float:
        return predict_held_out(
            detector, recording, split, spike_selection=selection
        ).local_log_likelihood

    out = np.zeros(n + 2)
    out[-2] = local([False] * n)
    out[-1] = local([True] * n)
    for electrode in range(n):
        out[electrode] = local([e == electrode for e in range(n)]) - out[-2]
    return out


def decompose_information(
    detector: Any,
    recording: ClusterlessRecording,
    split: HeldOutSplit,
    stride: int = TRAJECTORY_STRIDE,
) -> dict[str, Any]:
    """Per-electrode held-out Local-state LL of three nested versions of a mixture model.

    With ``lambda_e(x, m) = sum_k lambda_ek(x) N_k(m) + beta q(m)`` the fitted model:

    - ``full``: the model;
    - ``multiunit``: ``lambda_ek(x) -> Lambda_e(x) c_k / sum_j c_j``, the same summed
      rate map with mixture weights fixed, so marks carry no position information;
    - ``flat``: ``lambda_ek(x) -> c_k``, the component's mean rate over the training
      trajectory (the frozen-mark flat of :func:`~clusterless_high_d.comparison.scoring.frozen_flat`).

    ``full - multiunit`` is unit-identity information and ``multiunit - flat``
    multiunit-rate information; they add to ``full - flat`` by construction.

    Each term is evaluated as the detector's Local likelihood evaluates it:
    component rates at the animal's position at each spike's own time for the
    spike terms, at each bin centre for the expected count, background
    ``beta q(m)`` in every spike term, ``log(bin width)`` per spike, and the
    summed background rate in the no-spike term. A zero-rate electrode (no
    mixture) contributes its spikes' background terms equally to every variant,
    as the detector's background-only path does. ``full`` summed over
    electrodes plus ``background`` therefore reproduces the detector's
    held-out Local log likelihood (returned as ``detector_local_log_likelihood``
    for the check).

    Parameters
    ----------
    detector : NonLocalClusterlessDetector
        Fitted mark GLM, probe-mixture or flow-mixture detector.
    recording : ClusterlessRecording
    split : HeldOutSplit
    stride : int, optional
        Training-bin stride for the trajectory means ``c_k``.

    Returns
    -------
    dict
        ``full``, ``multiunit``, ``flat`` : NDArray, shape (n_electrodes, 2):
        per electrode, [spike term, no-spike term] in nats;
        ``background`` : float, the shared background no-spike term;
        ``identity``, ``multiunit_information`` : NDArray, shape (n_electrodes,),
        nats per held-out second;
        ``detector_local_log_likelihood`` : float;
        ``held_seconds`` : float; ``n_held_spikes`` : NDArray, shape (n_electrodes,).
    """
    import jax.numpy as jnp
    from non_local_detector.likelihoods.common import (
        LOG_RATE_EPS_HZ,
        get_position_at_time,
        snap_off_track_positions,
    )
    from non_local_detector.likelihoods.mark_reference import (
        background_log_intensity,
        background_rate,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import (
        glm_rates,
        make_spline_predict_matrix,
    )
    from non_local_detector.time_edges import time_edges_from_centers

    encoding = encoding_model(detector)
    environment = encoding["environment"]
    n = recording.n_electrodes
    train_design = _trajectory_design(
        encoding, recording, training_trajectory_times(recording, split, stride)
    )
    coefficients = [
        None if c is None or np.size(c) == 0 else jnp.asarray(c, dtype=jnp.float32)
        for c in encoding["rate_coefficients"]
    ]
    mean_rates = [
        None if c is None else np.asarray(glm_rates(train_design, c), float).mean(axis=0)
        for c in coefficients
    ]
    out = {v: np.zeros((n, 2)) for v in ("full", "multiunit", "flat")}
    background = 0.0
    n_held_spikes = np.zeros(n, int)
    for run in split.runs:
        edges = np.asarray(time_edges_from_centers(recording.time[run]))
        durations = np.diff(edges)
        exposure = durations * split.is_held[run]  # none in the bins decoded as missing
        run_time = recording.time[run]
        run_position = recording.position[run]
        row_position = snap_off_track_positions(
            get_position_at_time(
                run_time, run_position, 0.5 * (edges[:-1] + edges[1:]), environment
            ),
            environment,
        )
        row_design = jnp.asarray(
            make_spline_predict_matrix(encoding["emission_design_info"], row_position),
            dtype=jnp.float32,
        )
        background -= float(exposure.sum()) * background_rate(n)
        spike_times, marks = split.run_spikes(recording, run)
        for e, (times, electrode_marks) in enumerate(zip(spike_times, marks, strict=True)):
            n_held_spikes[e] += times.size
            rows = np.searchsorted(edges, times, side="right") - 1
            log_duration = np.log(durations[rows])
            log_background = np.asarray(
                background_log_intensity(
                    detector.mark_reference_[e], electrode_marks, LOG_RATE_EPS_HZ
                ),
                float,
            )
            mixture = encoding["mark_mixtures"][e]
            if mixture is None:  # zero-rate electrode: background only, in every variant
                for variant in out.values():
                    variant[e, 0] += float(np.sum(log_background + log_duration))
                continue
            spike_position = snap_off_track_positions(
                get_position_at_time(run_time, run_position, times, environment), environment
            )
            spike_design = jnp.asarray(
                make_spline_predict_matrix(encoding["emission_design_info"], spike_position),
                dtype=jnp.float32,
            )
            spike_rates = np.asarray(glm_rates(spike_design, coefficients[e]), float)
            row_rates = np.asarray(glm_rates(row_design, coefficients[e]), float)
            c = mean_rates[e]
            log_density = _mixture_log_component_density(mixture, electrode_marks, len(c))
            variants = {
                "full": (spike_rates, row_rates),
                "multiunit": (
                    spike_rates.sum(1, keepdims=True) * (c / c.sum())[None],
                    row_rates.sum(1, keepdims=True) * (c / c.sum())[None],
                ),
                "flat": (
                    np.broadcast_to(c, spike_rates.shape),
                    np.broadcast_to(c, row_rates.shape),
                ),
            }
            for name, (at_spikes, at_rows) in variants.items():
                spike_term = np.logaddexp(
                    logsumexp(log_density + np.log(at_spikes), axis=1), log_background
                )
                out[name][e, 0] += float(np.sum(spike_term + log_duration))
                out[name][e, 1] -= float(np.sum(exposure * at_rows.sum(axis=1)))
    held = split.held_seconds
    return {
        **out,
        "background": background,
        "identity": (out["full"] - out["multiunit"]).sum(axis=1) / held,
        "multiunit_information": (out["multiunit"] - out["flat"]).sum(axis=1) / held,
        "detector_local_log_likelihood": predict_held_out(
            detector, recording, split
        ).local_log_likelihood,
        "held_seconds": held,
        "n_held_spikes": n_held_spikes,
    }


def _mixture_log_component_density(mixture: Any, marks: NDArray, n_components: int) -> NDArray:
    """``log N_k(m)`` for every spike and component, shape (n_spikes, K), in blocks."""
    if len(marks) == 0:
        return np.zeros((0, n_components))
    return np.concatenate(
        [
            np.asarray(mixture.log_component_density(marks[i : i + MARK_BLOCK]), float)
            for i in range(0, len(marks), MARK_BLOCK)
        ]
    )


def mixture_log_density(mixture: Any, marks: NDArray) -> NDArray[np.float64]:
    """Position-marginal mark log density ``log sum_k w_k N_k(m)``, shape (n_spikes,)."""
    log_weights = np.log(np.maximum(np.asarray(mixture.weights, float), 1e-300))
    return logsumexp(
        _mixture_log_component_density(mixture, marks, mixture.n_components) + log_weights[None],
        axis=1,
    )


def held_out_marks(recording: ClusterlessRecording, split: HeldOutSplit) -> list[NDArray]:
    """Marks of every electrode's held-out spikes (nearest-bin rule)."""
    return [
        m[split.is_held[b]]
        for m, b in zip(recording.marks, split.spike_bins(recording), strict=True)
    ]


def training_marks(recording: ClusterlessRecording, split: HeldOutSplit) -> list[NDArray]:
    """Marks of every electrode's training spikes (nearest-bin rule)."""
    return [m[t] for m, t in zip(recording.marks, split.training_spikes(recording), strict=True)]


def mark_density_difference(
    model: Any, reference: Any, recording: ClusterlessRecording, split: HeldOutSplit
) -> dict[str, NDArray]:
    """Held-out mark log density of a model's mixtures against a reference's.

    Parameters
    ----------
    model, reference : NonLocalClusterlessDetector
        Fitted component-mixture detectors on the same fold.
    recording : ClusterlessRecording
    split : HeldOutSplit

    Returns
    -------
    dict
        ``model_mean``, ``reference_mean`` : NDArray, shape (n_electrodes,),
        mean log density per held-out spike (NaN for a zero-rate electrode);
        ``difference_per_second`` : NDArray, shape (n_electrodes,), summed
        (model - reference) log density per held-out second; ``identical`` :
        NDArray of bool, whether the two mixtures have equal weights and means.
    """
    model_mixtures = encoding_model(model)["mark_mixtures"]
    reference_mixtures = encoding_model(reference)["mark_mixtures"]
    n = recording.n_electrodes
    out = {
        "model_mean": np.full(n, np.nan),
        "reference_mean": np.full(n, np.nan),
        "difference_per_second": np.zeros(n),
        "identical": np.zeros(n, bool),
    }
    for e, marks in enumerate(held_out_marks(recording, split)):
        a, b = model_mixtures[e], reference_mixtures[e]
        if a is None or b is None or len(marks) == 0:
            continue
        la, lb = mixture_log_density(a, marks), mixture_log_density(b, marks)
        out["model_mean"][e], out["reference_mean"][e] = la.mean(), lb.mean()
        out["difference_per_second"][e] = (la - lb).sum() / split.held_seconds
        out["identical"][e] = (
            np.shape(a.weights) == np.shape(b.weights)
            and np.allclose(a.weights, b.weights)
            and np.allclose(a.means, b.means)
        )
    return out


def channel_marginal_moments(mixture: Any) -> tuple[NDArray, NDArray]:
    """Per-component 1-D marginal mean and variance on every channel, each shape (K, C).

    Supports the Gaussian mark mixture (``precisions_cholesky``) and the probe
    mixture without noise whitening or heavy tails (a Gaussian per component).
    """
    if hasattr(mixture, "precisions_cholesky"):
        chol = np.asarray(mixture.precisions_cholesky, float)
        precision = np.einsum("kij,klj->kil", chol, chol)
        covariance = np.linalg.inv(precision)
        return np.asarray(mixture.means, float), np.diagonal(covariance, axis1=1, axis2=2)
    if (
        getattr(mixture, "noise_whitener", None) is not None
        or getattr(mixture, "tail_df", None) is not None
    ):
        raise TypeError("channel marginals need a probe mixture without noise whitening or tails")
    if not hasattr(mixture, "support_mask"):
        raise TypeError(f"no closed-form channel marginals for {type(mixture).__name__}")
    n_components = mixture.n_components
    mean = np.tile(mixture.background_mean, (n_components, 1)).astype(float)
    variance = np.tile(mixture.noise_variance, (n_components, 1)).astype(float)
    for k in range(n_components):
        on_support = mixture.support_mask[k]
        channels = mixture.support_indices[k, on_support]
        basis = mixture.basis[k, on_support, :]
        standardized = (
            1.0 - np.sum(basis**2, 1) + np.sum(mixture.basis_variances[k][None] * basis**2, 1)
        )
        mean[k, channels] = mixture.means[k, on_support]
        variance[k, channels] = mixture.noise_variance[channels] * standardized
    return mean, variance


def marginal_pit_calibration(mixture: Any, marks: NDArray) -> dict[str, NDArray]:
    """Per-channel marginal log score and PIT calibration of a mark mixture.

    The 1-D marginal of channel ``c`` is ``sum_k w_k N(mu_kc, var_kc)``. For
    calibrated marks the PIT values ``F_c(m_c)`` are uniform; the KS distance
    from uniform is about ``1.36 / sqrt(n)`` at the 5% level by chance.

    Parameters
    ----------
    mixture : MarkMixture or ProbeMarkMixture
    marks : NDArray, shape (n_spikes, n_channels)
        Held-out marks.

    Returns
    -------
    dict
        ``log_score`` : NDArray, shape (n_channels,), mean marginal log density;
        ``ks`` : NDArray, shape (n_channels,), PIT KS distance from uniform.
    """
    mean, variance = channel_marginal_moments(mixture)
    sd = np.sqrt(variance)
    weights = np.asarray(mixture.weights, float)
    z = (np.asarray(marks, float)[:, None, :] - mean[None]) / sd[None]  # (N, K, C)
    log_score = logsumexp(
        np.log(weights)[None, :, None] + norm.logpdf(z) - np.log(sd)[None], axis=1
    ).mean(axis=0)
    pit = np.sort(np.einsum("k,nkc->nc", weights, norm.cdf(z)), axis=0)
    n = len(pit)
    upper = np.arange(1, n + 1)[:, None] / n
    lower = np.arange(0, n)[:, None] / n
    ks = np.maximum(np.abs(pit - upper), np.abs(pit - lower)).max(axis=0)
    return {"log_score": log_score, "ks": ks}


def within_unit_structure(
    detector: Any,
    recording: ClusterlessRecording,
    split: HeldOutSplit,
    min_spikes: int = 300,
    confident: float = 0.9,
) -> NDArray[np.float64]:
    """Does a component's waveform change with firing history or with where it fires?

    For each component with at least ``min_spikes`` confidently assigned
    (responsibility > ``confident``) training spikes: the peak-channel amplitude
    (largest ``|median|`` channel, sign-flipped so larger means bigger) of its
    spikes, split by (a) the interval to the previous confidently assigned spike
    of the same component (< 10 ms burst vs > 50 ms isolated) and (b) the
    component's own rate at the spike's position (top quintile = in-field core
    vs bottom 40%). Effects are in units of the component's peak-channel
    amplitude SD.

    Returns
    -------
    rows : NDArray, shape (n_components_analysed, 8)
        Columns: electrode, component, n spikes, amplitude SD, burst effect,
        n burst spikes, in-field effect, mixture weight. The burst effect is NaN
        with fewer than 30 burst spikes.
    """
    import jax.numpy as jnp
    from non_local_detector.likelihoods.sorted_spikes_glm import glm_rates

    encoding = encoding_model(detector)
    rows = []
    training = split.training_spikes(recording)
    for e, (mixture, coefficients) in enumerate(
        zip(encoding["mark_mixtures"], encoding["rate_coefficients"], strict=True)
    ):
        if mixture is None:
            continue
        times, marks = recording.spike_times[e][training[e]], recording.marks[e][training[e]]
        responsibilities = np.concatenate(
            [
                mixture.responsibilities(marks[i : i + MARK_BLOCK])
                for i in range(0, len(marks), MARK_BLOCK)
            ]
        )
        assigned, is_confident = responsibilities.argmax(1), responsibilities.max(1) > confident
        rate = np.asarray(
            glm_rates(
                _trajectory_design(encoding, recording, times),
                jnp.asarray(coefficients, dtype=jnp.float32),
            ),
            float,
        )
        for k in range(mixture.n_components):
            selected = np.flatnonzero(is_confident & (assigned == k))
            if selected.size < min_spikes:
                continue
            component_marks = marks[selected]
            peak = int(np.argmax(np.abs(np.median(component_marks, 0))))
            amplitude = component_marks[:, peak] * np.sign(np.median(component_marks[:, peak]))
            sd = amplitude.std()
            interval = np.diff(times[selected], prepend=-np.inf)
            burst, isolated = interval < 0.010, interval > 0.050
            own_rate = rate[selected, k]
            core = own_rate >= np.quantile(own_rate, 0.8)
            edge = own_rate <= np.quantile(own_rate, 0.4)
            burst_effect = (
                (amplitude[burst].mean() - amplitude[isolated].mean()) / sd
                if burst.sum() >= 30
                else np.nan
            )
            field_effect = (amplitude[core].mean() - amplitude[edge].mean()) / sd
            rows.append(
                (
                    e,
                    k,
                    selected.size,
                    sd,
                    burst_effect,
                    int(burst.sum()),
                    field_effect,
                    float(mixture.weights[k]),
                )
            )
    return np.array(rows, float).reshape(-1, 8)
