"""Decoding error on a track whose two ends are the same place.

The decoder has a continuous and a fragmented state and no Local state, so it is never
given the animal's position. Its error is measured the short way round the loop, in
held-out time while the animal runs.

Distance from the animal is a check, not the truth: theta sequences and replay are real
departures from it. Compare likelihoods on held-out shanks before ranking them.

``identity`` repeats the decode without the total spike count, which says where in the
likelihood a difference comes from. Report ``full`` as the decoder's error.
"""

from __future__ import annotations

import time
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from clusterless_high_d.comparison.candidates import Candidate
from clusterless_high_d.comparison.data import ClusterlessRecording, HeldOutSplit
from clusterless_high_d.comparison.metrics import env_coordinates, peak_device_bytes


def loop_distance(a: ArrayLike, b: ArrayLike, length: float) -> NDArray[np.float64]:
    """Shortest distance between positions around a loop of the given length."""
    distance = np.abs(np.asarray(a, float) - np.asarray(b, float)) % length
    return np.minimum(distance, length - distance)


def split_total_count(
    log_likelihood: NDArray, counts: NDArray, rates: NDArray, bin_seconds: float
) -> tuple[NDArray, NDArray]:
    """Split a clusterless log likelihood into how many spikes fired and which cells.

    Parameters
    ----------
    log_likelihood : NDArray, shape (n_time, n_bins)
    counts : NDArray, shape (n_time, n_electrodes)
        Spikes per decode bin.
    rates : NDArray, shape (n_electrodes, n_bins)
        Expected rate of each electrode at each position, Hz.
    bin_seconds : float

    Returns
    -------
    count, identity : NDArray, each shape (n_time, n_bins)
        Their sum is ``log_likelihood``.
    """
    count = counts @ np.log(rates) - rates.sum(axis=0) * bin_seconds
    return count, log_likelihood - count


@jax.jit
def smooth(log_likelihood: jax.Array, transition: jax.Array, initial: jax.Array) -> jax.Array:
    """Acausal posterior of a hidden Markov model, shape (n_time, n_state_bins)."""

    def forward(prior, row):
        filtered = prior * jnp.exp(row - row.max())
        filtered = filtered / filtered.sum()
        predicted = filtered @ transition
        return predicted / predicted.sum(), (filtered, prior)

    def backward(later, step):
        filtered, predicted = step
        ratio = jnp.where(predicted > 0, later / jnp.maximum(predicted, 1e-30), 0.0)
        smoothed = filtered * (transition @ ratio)
        smoothed = smoothed / smoothed.sum()
        return smoothed, smoothed

    _, (filtered, prior) = jax.lax.scan(forward, initial / initial.sum(), log_likelihood)
    _, smoothed = jax.lax.scan(backward, filtered[-1], (filtered[:-1], prior[1:]), reverse=True)
    return jnp.concatenate([smoothed, filtered[-1:]])


def fit_position_classifier(
    candidate: Candidate, recording: ClusterlessRecording, split: HeldOutSplit, run_speed: float
) -> Any:
    """A continuous/fragmented classifier fitted on training bins faster than ``run_speed``."""
    from non_local_detector import ContFragClusterlessClassifier

    classifier = ContFragClusterlessClassifier(
        environments=recording.make_environment(),
        clusterless_algorithm=candidate.algorithm,
        clusterless_algorithm_params=candidate.resolve_params(recording),
        sampling_frequency=recording.sampling_frequency,
    )
    classifier.fit(
        recording.time,
        recording.position,
        recording.spike_times,
        recording.marks,
        is_training=split.is_training & (recording.speed > run_speed),
    )
    return classifier


def _electrode_rates(classifier: Any, recording: ClusterlessRecording) -> NDArray[np.float64]:
    """Expected rate of every electrode at every place bin of a fitted probe mixture, Hz."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import electrode_ground_intensity

    (encoding,) = classifier.encoding_model_.values()
    centres = np.asarray(classifier.environments_[0].place_bin_centers_)[:, 0]
    nodes = recording.environment["track_graph"].nodes(data="pos")
    (u, v), *_ = recording.environment["edge_order"]
    start, end = np.asarray(nodes[u], float), np.asarray(nodes[v], float)
    along = centres[:, None] / np.linalg.norm(end - start)
    positions = start + along * (end - start)
    rates = [
        electrode_ground_intensity(encoding, e, positions) for e in range(recording.n_electrodes)
    ]
    return np.stack(rates).astype(float)


def score_loop_fold(
    candidate: Candidate,
    recording: ClusterlessRecording,
    split: HeldOutSplit,
    run_speed: float = 4.0,
) -> dict[str, Any]:
    """Fit on one fold's training running time and score its held-out running time.

    Parameters
    ----------
    candidate : Candidate
        A probe mixture (``probe``) also gets the ``identity`` and ``count`` decodes.
    recording : ClusterlessRecording
        Its track graph must be a single edge, whose ends are the same place.
    split : HeldOutSplit
    run_speed : float, optional
        cm/s; slower time is neither trained on nor scored.

    Returns
    -------
    dict
        ``decodes`` : {name: {"median_cm", "p75_cm", "within_20cm"}};
        ``chance_median_cm`` : the full decode against the animal half the scored bins later;
        ``fit_seconds``, ``n_scored_bins``, ``loop_length_cm``, ``peak_device_bytes``.
    """
    from non_local_detector.time_edges import time_edges_from_centers

    graph = recording.environment.get("track_graph")
    if graph is None or graph.number_of_edges() != 1:
        raise ValueError("a loop recording needs a track graph with exactly one edge")
    ((_, _, length),) = graph.edges(data="distance")
    start = time.perf_counter()
    classifier = fit_position_classifier(candidate, recording, split, run_speed)
    fit_seconds = time.perf_counter() - start
    env = classifier.environments_[0]
    centres = np.asarray(env.place_bin_centers_)[:, 0]
    states = np.asarray(classifier.state_ind_)
    transition = jnp.asarray(
        np.asarray(classifier.continuous_state_transitions_)
        * np.asarray(classifier.discrete_state_transitions_)[np.ix_(states, states)],
        jnp.float32,
    )
    initial = jnp.asarray(np.asarray(classifier.initial_conditions_), jnp.float32)
    n_states = states.size // centres.size
    rates = _electrode_rates(classifier, recording) if candidate.family == "probe" else None

    decoded: dict[str, list[NDArray]] = {}
    for run in split.runs:
        spike_times, marks = split.run_spikes(recording, run)
        edges = time_edges_from_centers(recording.time[run])
        observed = split.is_held[run]
        full = np.asarray(
            classifier.compute_log_likelihood(
                None, None, spike_times, marks, time_edges=edges, is_missing=split.missing(run)
            ),
            float,
        )[:, : centres.size]  # every state sees the same likelihood of position
        parts = {"full": full}
        if rates is not None:
            counts = np.stack([np.histogram(s, edges)[0] for s in spike_times], axis=1)
            parts["count"], parts["identity"] = split_total_count(
                full, counts, rates, recording.bin_seconds
            )
        for name, part in parts.items():
            part[~observed] = 0.0
            tiled = jnp.asarray(np.tile(part, n_states), jnp.float32)
            posterior = np.asarray(smooth(tiled, transition, initial))
            by_position = posterior.reshape(len(run), n_states, -1).sum(axis=1)
            decoded.setdefault(name, []).append(centres[by_position.argmax(axis=1)][observed])

    held = np.flatnonzero(split.is_held)
    running = recording.speed[held] > run_speed
    animal = env_coordinates(env, recording.position[held])[running, 0]
    error = partial(loop_distance, length=length)
    position = {name: np.concatenate(runs)[running] for name, runs in decoded.items()}
    decodes = {}
    for name, values in position.items():
        errors = error(values, animal)
        decodes[name] = {
            "median_cm": float(np.median(errors)),
            "p75_cm": float(np.percentile(errors, 75)),
            "within_20cm": float(np.mean(errors < 20)),
        }
    later = np.roll(animal, running.sum() // 2)
    return {
        "decodes": decodes,
        "chance_median_cm": float(np.median(error(position["full"], later))),
        "fit_seconds": fit_seconds,
        "n_scored_bins": int(running.sum()),
        "loop_length_cm": float(length),
        "peak_device_bytes": peak_device_bytes(),
    }
