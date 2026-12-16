"""PCA of noise-whitened waveform clips, as clusterless marks.

Clips are flattened, whitened by the measured space-time noise, and projected on the
directions with the most training variance relative to the noise. Scores are divided by
their training SD, and the noise covariance is carried through the same map, so a
likelihood that uses measured noise gets the right one.

Fit on training spikes only. The fit needs just the count, mean and covariance of the
training clips, so clips too large for memory can be accumulated with :func:`moments`.

Clip length matters: on a probe where spikes of different cells often fall in one clip,
a longer clip carries more of the neighbours' waveforms. One sample at the clip centre
with every component kept is equivalent to amplitude marks.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def moments(batches: Iterable[NDArray]) -> tuple[int, NDArray[np.float64], NDArray[np.float64]]:
    """Count, mean (n_values,) and covariance (n_values, n_values) over batches of rows."""
    n, first, second = 0, 0.0, 0.0
    for batch in batches:
        batch = np.asarray(batch, np.float64)
        n += batch.shape[0]
        first = first + batch.sum(axis=0)
        second = second + batch.T @ batch
    if n == 0:
        raise ValueError("no rows to average")
    mean = first / n
    return n, mean, second / n - np.outer(mean, mean)


@dataclass(frozen=True)
class WhitenedPCA:
    """A fitted map from flattened clips to standardized scores.

    Attributes
    ----------
    mean : NDArray, shape (n_values,)
    projection : NDArray, shape (n_values, n_components)
        Scores are ``(clips - mean) @ projection`` and have unit training variance.
    noise_covariance : NDArray, shape (n_components, n_components)
        Noise covariance of the scores.
    variance_ratios : NDArray, shape (n_whitened,)
        Training variance over noise variance along every whitened direction, descending.
    """

    mean: NDArray[np.float64]
    projection: NDArray[np.float64]
    noise_covariance: NDArray[np.float64]
    variance_ratios: NDArray[np.float64]

    def transform(self, clips: NDArray) -> NDArray[np.float32]:
        """Scores of flattened clips, shape (n_spikes, n_components)."""
        centred = np.asarray(clips, np.float32) - self.mean.astype(np.float32)
        return centred @ self.projection.astype(np.float32)

    def signal_fraction(self, n_components: int) -> float:
        """Share of the variance above noise that the first components keep."""
        signal = np.clip(self.variance_ratios - 1.0, 0.0, None)
        return float(signal[:n_components].sum() / signal.sum())


def fit_whitened_pca(
    mean: NDArray,
    covariance: NDArray,
    noise_covariance: NDArray,
    n_components: int = 16,
    relative_cut: float = 1e-3,
    absolute_cut: float = 1.0,
) -> WhitenedPCA:
    """Fit from the training clips' mean and covariance (see :func:`moments`).

    Parameters
    ----------
    mean : NDArray, shape (n_values,)
    covariance, noise_covariance : NDArray, shape (n_values, n_values)
        Of the training clips, and of the noise, in the same units and order.
    n_components : int, optional
    relative_cut, absolute_cut : float, optional
        Noise directions are dropped when their variance is not above both
        ``relative_cut`` times the largest and ``absolute_cut`` (squared clip units).

    Returns
    -------
    WhitenedPCA
    """
    noise_values, noise_vectors = np.linalg.eigh(noise_covariance)
    kept = noise_values > max(relative_cut * noise_values.max(), absolute_cut)
    if not 1 <= n_components <= kept.sum():
        raise ValueError(f"n_components {n_components} is outside 1..{int(kept.sum())}")
    whitener = noise_vectors[:, kept] / np.sqrt(noise_values[kept])
    ratios, directions = np.linalg.eigh(whitener.T @ covariance @ whitener)
    ratios, directions = ratios[::-1], directions[:, ::-1]
    projection = whitener @ directions[:, :n_components]
    largest = np.abs(projection).argmax(axis=0)
    projection *= np.sign(projection[largest, np.arange(n_components)])
    projection /= np.sqrt(ratios[:n_components])
    noise = projection.T @ noise_covariance @ projection
    return WhitenedPCA(np.asarray(mean, float), projection, (noise + noise.T) / 2, ratios)
