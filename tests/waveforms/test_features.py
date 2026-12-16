"""Whitened PCA: scaling, invariances and what it keeps."""

import numpy as np
import pytest

from clusterless_high_d.waveforms.features import fit_whitened_pca, moments

D = 12


@pytest.fixture(scope="module")
def data():
    """Clips = two signal directions + correlated noise of known covariance."""
    rng = np.random.default_rng(0)
    root = np.linalg.qr(rng.normal(size=(D, D)))[0] * np.linspace(3, 12, D)  # SDs 3-12 uV
    noise = root @ root.T
    signal = rng.normal(size=(2, D)) * np.array([[40.0], [25.0]])
    clips = rng.normal(size=(20_000, 2)) @ signal + rng.normal(size=(20_000, D)) @ root.T - 30
    return clips.astype(np.float32), noise, signal


def fit(clips, noise, **kwargs):
    _, mean, covariance = moments([clips])
    return fit_whitened_pca(mean, covariance, noise, **kwargs)


def test_moments_do_not_depend_on_batches(data):
    clips = data[0]
    n, mean, covariance = moments(np.array_split(clips, 7))
    assert n == len(clips)
    np.testing.assert_allclose(mean, clips.mean(axis=0, dtype=float))
    np.testing.assert_allclose(covariance, np.cov(clips.T.astype(float), bias=True), rtol=1e-6)
    with pytest.raises(ValueError, match="no rows"):
        moments([])


def test_training_scores_are_standardized_and_uncorrelated(data):
    clips, noise, _ = data
    scores = fit(clips, noise, n_components=5).transform(clips)
    assert scores.shape == (len(clips), 5)
    np.testing.assert_allclose(scores.mean(axis=0), 0, atol=1e-3)
    np.testing.assert_allclose(np.cov(scores.T, bias=True), np.eye(5), atol=1e-3)


def test_two_components_keep_a_two_dimensional_signal(data):
    clips, noise, signal = data
    pca = fit(clips, noise, n_components=2)
    assert pca.signal_fraction(2) > 0.99
    assert np.all(pca.variance_ratios[2:] < 1.2)
    np.testing.assert_allclose(
        pca.noise_covariance, np.diag(1 / pca.variance_ratios[:2]), atol=1e-9
    )
    # the signal directions survive the projection; a direction absent from it does not matter
    assert np.linalg.matrix_rank(signal @ pca.projection) == 2


def test_noise_covariance_is_that_of_projected_noise(data):
    clips, noise, _ = data
    pca = fit(clips, noise, n_components=4)
    rng = np.random.default_rng(1)
    samples = rng.multivariate_normal(np.zeros(D), noise, 200_000) @ pca.projection
    np.testing.assert_allclose(np.cov(samples.T), pca.noise_covariance, atol=0.01)


def test_all_components_preserve_noise_scaled_distances(data):
    """With every component, marks are an invertible linear map: nothing is lost."""
    clips, noise, _ = data
    pca = fit(clips, noise, n_components=D)
    difference = (clips[0] - clips[1]).astype(float)
    scores = pca.transform(clips[:2]).astype(float)
    raw = difference @ np.linalg.solve(noise, difference)
    projected = (scores[0] - scores[1]) @ np.linalg.solve(
        pca.noise_covariance, scores[0] - scores[1]
    )
    assert projected == pytest.approx(raw, rel=1e-3)


def test_too_many_components_is_an_error(data):
    with pytest.raises(ValueError, match="outside 1..12"):
        fit(data[0], data[1], n_components=13)
