"""The oracle likelihood: Poisson log likelihood of binned spikes under known place fields."""

import numpy as np
import pytest

from clusterless_high_d.mearec_sim.oracle import oracle_log_likelihood


def test_oracle_matches_poisson_by_hand():
    """3 units, 2 place bins, 3 time bins of unequal width, checked against hand-computed values."""
    fields = np.array([[2.0, 4.0], [1.0, 0.5], [10.0, 20.0]])  # Hz, (n_units, n_bins)
    spike_times = [
        np.array([0.05, 0.12]),  # time bins 0 and 1
        np.array(
            [0.05, 0.06, 0.4]
        ),  # time bin 0 twice; 0.4 is on the last edge, which is exclusive
        np.array([0.3]),  # time bin 2
    ]
    time_edges = np.array([0.0, 0.1, 0.2, 0.4])  # widths 0.1, 0.1, 0.2
    bin_centers = np.array([0.5, 1.5])  # the field grid's own centres: no interpolation
    result = oracle_log_likelihood(fields, spike_times, time_edges, bin_centers)
    assert result.shape == (3, 2)

    # time bin 0, place bin 0: counts (1, 2, 0), means (0.2, 0.1, 1.0)
    hand = (np.log(0.2) - 0.2) + (2 * np.log(0.1) - 0.1) + (-1.0)
    np.testing.assert_allclose(result[0, 0], hand, rtol=0, atol=1e-10)
    # time bin 2, place bin 1: counts (0, 0, 1), means (0.8, 0.1, 4.0)
    hand = -0.8 - 0.1 + (np.log(4.0) - 4.0)
    np.testing.assert_allclose(result[2, 1], hand, rtol=0, atol=1e-10)

    counts = np.array([[1, 2, 0], [1, 0, 0], [0, 0, 1]])  # (n_time, n_units)
    widths = np.array([0.1, 0.1, 0.2])
    expected = np.zeros((3, 2))
    for t in range(3):
        for b in range(2):
            for u in range(3):
                mean = fields[u, b] * widths[t]
                expected[t, b] += counts[t, u] * np.log(mean) - mean
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-10)


def test_fields_are_interpolated_periodically_onto_the_bin_centres():
    """A 4 cm loop's fields are read at centres off the grid, wrapping across the seam."""
    fields = np.array([[1.0, 2.0, 3.0, 5.0]])  # grid centres 0.5, 1.5, 2.5, 3.5 on a 4 cm loop
    edges = np.array([0.0, 1.0])  # one 1 s bin, no spikes: the log likelihood is minus the field
    centers = np.array(
        [1.0, 3.5, 4.0]
    )  # between bins 0 and 1; on bin 3; on the seam of bins 3 and 0
    result = oracle_log_likelihood(fields, [np.array([])], edges, centers)
    np.testing.assert_allclose(result[0], -np.array([1.5, 5.0, 3.0]), rtol=0, atol=1e-12)


def test_nonpositive_field_raises():
    with pytest.raises(ValueError, match="positive"):
        oracle_log_likelihood(
            np.array([[1.0, 0.0]]), [np.array([0.5])], np.array([0.0, 1.0]), np.array([0.5, 1.5])
        )
