"""Descriptive held-out metrics accumulated over prediction runs.

Ported from the November harness's ``eval_metrics.py`` with the same definitions,
so its numbers can be reproduced. :class:`HeldOutMetrics` reduces each
prediction result as it arrives; the ``(n_time, n_state_bins)`` arrays are never
kept across runs.

local_log_likelihood
    Sum over held-out bins of the Local state's log likelihood: per bin
    ``sum_spikes log(lambda(x_true, m) dt) - Lambda(x_true) dt``, background
    included.
coverage_50, coverage_95
    Running bins (speed > ``RUN_SPEED``): fraction whose true interior bin lies
    in the 50% / 95% highest-density set of ``p(x | non-local)`` (Non-Local
    Continuous + Fragmented, renormalized). A bin is in the level-``L`` set iff
    the mass of bins strictly more probable than it is below ``L``. Unlike
    :func:`clusterless_high_d.evaluation.hpd_coverage`, ties are not split.
median_map_error_running
    Running bins: distance from the animal to the MAP bin of ``p(x | non-local)``;
    along the track graph when the environment has one, else Euclidean to the
    MAP bin centre.
non_local_fraction_running
    Mean over running bins of the summed non-local state probabilities. It is
    descriptive: theta sequences make non-local content during running legitimate.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

RUN_SPEED = 10.0  # cm/s
NON_LOCAL_STATES = ("Non-Local Continuous", "Non-Local Fragmented")
LN2 = float(np.log(2.0))


def interior_index_map(env: Any) -> NDArray[np.intp]:
    """Full bin index -> interior bin index (-1 for a bin off the track interior)."""
    interior = np.asarray(env.is_track_interior_).ravel()
    out = np.full(interior.size, -1, int)
    out[interior] = np.arange(interior.sum())
    return out


def env_coordinates(env: Any, positions: NDArray) -> NDArray[np.float64]:
    """Positions in the environment's bin coordinates (linearized on a track graph)."""
    positions = np.asarray(positions, float)
    if positions.ndim == 1:
        positions = positions[:, None]
    if env.track_graph is not None and positions.shape[1] > 1:
        positions = np.asarray(env._linear_position(positions), float)[:, None]
    return positions


def true_interior_bins(env: Any, positions: NDArray) -> NDArray[np.intp]:
    """Interior bin index of each position."""
    full = np.asarray(env.get_bin_ind(env_coordinates(env, positions)))
    index = interior_index_map(env)[full]
    if np.any(index < 0):
        raise ValueError(f"{np.sum(index < 0)} positions map to non-interior bins")
    return index


def non_local_conditional(result: Any, env: Any) -> NDArray[np.float64]:
    """``p(x | non-local)`` on the interior bins, shape (n_time, n_interior_bins)."""
    state = result["state"].values
    posterior = result["acausal_posterior"].values
    continuous = state == NON_LOCAL_STATES[0]
    fragmented = state == NON_LOCAL_STATES[1]
    non_local = np.nan_to_num(
        posterior[:, continuous].astype(np.float64) + posterior[:, fragmented]
    )
    interior = np.asarray(env.is_track_interior_).ravel()
    if non_local.shape[1] == interior.size and interior.size != interior.sum():
        non_local = non_local[:, interior]  # columns are all bins; drop gap bins
    elif non_local.shape[1] != interior.sum():
        raise ValueError(
            f"non-local columns {non_local.shape[1]} match neither {interior.size} bins "
            f"nor {interior.sum()} interior bins"
        )
    return non_local / np.maximum(non_local.sum(axis=1, keepdims=True), 1e-300)


def hpd_membership(
    conditional: NDArray, true_bin: NDArray[np.intp], levels: tuple[float, ...] = (0.5, 0.95)
) -> NDArray[np.bool_]:
    """Whether the true bin lies in each level's HPD set, shape (n_levels, n_time)."""
    p_true = conditional[np.arange(conditional.shape[0]), true_bin]
    mass_above = np.where(conditional > p_true[:, None], conditional, 0.0).sum(axis=1)
    return np.stack([mass_above < level for level in levels])


def map_errors(
    env: Any, positions: NDArray, map_bin: NDArray[np.intp], chunk: int = 4096
) -> NDArray[np.float64]:
    """Distance from each position to its MAP interior bin, shape (n_time,)."""
    positions = np.asarray(positions, float)
    if env.track_graph is not None:
        out = np.empty(len(map_bin))
        for start in range(0, len(map_bin), chunk):
            distance = env.get_distances_to_interior_bins(
                env_coordinates(env, positions[start : start + chunk])
            )
            out[start : start + chunk] = distance[
                np.arange(distance.shape[0]), map_bin[start : start + chunk]
            ]
        return out
    centers = np.asarray(env.place_bin_centers_)[np.asarray(env.is_track_interior_).ravel()]
    return np.linalg.norm(centers[map_bin] - positions, axis=1)


class HeldOutMetrics:
    """Accumulate the descriptive metrics over held-out prediction results (one per run)."""

    def __init__(self, env: Any) -> None:
        self.env = env
        self.local_ll = 0.0
        self.covered = np.zeros(2)
        self.n_running = 0
        self.errors: list[NDArray] = []
        self.non_local_sum = 0.0

    def add(self, result: Any, positions: NDArray, speed: NDArray) -> None:
        """Reduce one prediction result (``return_outputs="log_likelihood"``)."""
        local = result["state"].values == "Local"
        if local.sum() != 1:
            raise ValueError(f"expected one Local column, found {local.sum()}")
        self.local_ll += float(np.sum(result["log_likelihood"].values[:, local], dtype=np.float64))
        running = np.asarray(speed) > RUN_SPEED
        if not running.any():
            return
        conditional = non_local_conditional(result, self.env)[running]
        position = np.asarray(positions)[running]
        true_bin = true_interior_bins(self.env, position)
        self.covered += hpd_membership(conditional, true_bin).sum(axis=1)
        self.n_running += int(running.sum())
        self.errors.append(map_errors(self.env, position, conditional.argmax(axis=1)))
        state_probabilities = result["acausal_state_probabilities"]
        names = [str(s) for s in state_probabilities["states"].values]
        columns = [names.index(s) for s in NON_LOCAL_STATES]
        self.non_local_sum += float(
            np.asarray(state_probabilities.values, np.float64)[running][:, columns].sum()
        )

    def summary(self) -> dict[str, float]:
        """The accumulated metrics."""
        errors = np.concatenate(self.errors) if self.errors else np.array([np.nan])
        n = max(self.n_running, 1)
        return {
            "local_log_likelihood": self.local_ll,
            "coverage_50": float(self.covered[0] / n),
            "coverage_95": float(self.covered[1] / n),
            "median_map_error_running": float(np.median(errors)),
            "non_local_fraction_running": self.non_local_sum / n,
            "n_running_bins": self.n_running,
        }


def bits_per_spike(local_ll_model: float, local_ll_reference: float, n_spikes: int) -> float:
    """Local-state information per held-out spike, bits."""
    return (local_ll_model - local_ll_reference) / max(n_spikes, 1) / LN2


def peak_device_bytes() -> int | None:
    """Peak memory of the first JAX device (None on backends without memory stats)."""
    import jax

    stats = jax.devices()[0].memory_stats()
    return None if not stats else int(stats.get("peak_bytes_in_use", 0))
