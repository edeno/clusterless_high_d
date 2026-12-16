"""Space-time noise: recovers a known covariance and leaves spikes out."""

import numpy as np
import pytest

from clusterless_high_d.waveforms.noise import (
    clip_window,
    raise_correlation_eigenvalues,
    space_time_noise_covariance,
)

LOCATIONS = np.column_stack([np.zeros(4), [0.0, 50.0, 400.0, 450.0]])
N = 200_000
MIX = np.array([[5.0, 0, 0, 0], [3.0, 4.0, 0, 0], [0, 0, 5.0, 0], [0, 1.0, 2.0, 4.0]])


@pytest.fixture(scope="module")
def noise():
    """White noise mixed across contacts, then averaged over two samples in time."""
    white = np.random.default_rng(0).normal(size=(N + 1, 4)) @ MIX.T
    return ((white[1:] + white[:-1]) / np.sqrt(2)).astype(np.float32)


def estimate(traces, sample, contact):
    return space_time_noise_covariance(
        lambda a, b: traces[a:b], N, LOCATIONS, sample, contact, np.random.default_rng(1),
        clip_length=4, n_windows=18, window=10_000,
    )  # fmt: skip


def test_recovers_space_and_time_structure(noise):
    covariance = estimate(noise, np.array([], int), np.array([], int))
    lag_correlation = np.eye(4) + 0.5 * (np.eye(4, k=1) + np.eye(4, k=-1))
    expected = np.kron(lag_correlation, MIX @ MIX.T)
    np.testing.assert_allclose(covariance, expected, atol=0.6)
    np.testing.assert_array_equal(covariance, covariance.T)
    np.testing.assert_array_equal(clip_window(covariance, 4, 1, 3), covariance[4:12, 4:12])


def test_spikes_do_not_inflate_the_noise(noise):
    traces = noise.copy()
    sample = np.arange(500, N - 500, 400)
    contact = np.tile([0, 3], sample.size)[: sample.size]
    for s, c in zip(sample, contact, strict=True):
        group = [0, 1] if c == 0 else [2, 3]  # a spike reaches contacts within 100 um
        traces[s - 10 : s + 10, group] -= 200
    clean = estimate(noise, np.array([], int), np.array([], int))
    np.testing.assert_allclose(estimate(traces, sample, contact), clean, atol=1.0)


def test_a_pair_that_is_never_quiet_is_an_error(noise):
    sample = np.arange(0, N, 50)
    with pytest.raises(ValueError, match="never quiet"):
        estimate(noise, sample, np.zeros(sample.size, int))


def test_raise_correlation_eigenvalues():
    covariance = np.array([[4.0, 2.2], [2.2, 1.0]])  # correlation 1.1: not a covariance
    fixed = raise_correlation_eigenvalues(covariance, 0.02)
    sd = np.sqrt(np.diag(covariance))
    assert np.linalg.eigvalsh(fixed / np.outer(sd, sd))[0] == pytest.approx(0.02)
    good = np.array([[4.0, 1.0], [1.0, 1.0]])
    np.testing.assert_allclose(raise_correlation_eigenvalues(good, 0.02), good)
