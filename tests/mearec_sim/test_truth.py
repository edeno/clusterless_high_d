"""Planted truth: reading every planted unit, and pairing detections and spikes near the unit's peak contact."""

import h5py
import numpy as np

from clusterless_high_d.mearec_sim.truth import (
    TRUTH_RADIUS_UM,
    isolated_spikes,
    near_pairs,
    pair_detections_to_planted,
    planted_spikes,
    read_planted,
)

TOL_S = 5e-4


def test_pairing_at_one_depth_gives_each_planted_spike_one_detection():
    planted = np.array([1.0, 2.0, 3.0, 3.0002])
    # 1.0: a main detection and an earlier double; 2.0: none in reach; 3.0 and 3.0002 claim the
    # same detection; 5.0 is unexplained
    detections = np.array([0.9997, 1.00003, 2.0007, 3.0001, 5.0])
    claimed_by, near = pair_detections_to_planted(
        detections, np.zeros(5), planted, np.zeros(4), TOL_S
    )
    np.testing.assert_array_equal(claimed_by >= 0, [False, True, False, True, False])
    np.testing.assert_array_equal(near, [True, True, False, True, False])


def test_distant_units_firing_close_in_time_keep_their_own_detections():
    """Units 1 mm apart firing 0.1 ms apart: by time alone the later spike would claim the earlier one's detection."""
    planted_time, planted_depth = np.array([1.0, 1.0001]), np.array([1000.0, 2000.0])
    # unit A's detection is 0.04 ms from unit B's spike and 0.06 ms from A's own; B's detection is 0.15 ms off
    detection_time, detection_depth = np.array([1.00006, 1.00025]), np.array([1000.0, 2000.0])
    claimed_by, near = pair_detections_to_planted(
        detection_time, detection_depth, planted_time, planted_depth, TOL_S
    )
    np.testing.assert_array_equal(claimed_by, [0, 1])
    np.testing.assert_array_equal(near, [True, True])


def test_a_planted_spike_claims_the_detection_on_its_peak_contact():
    """Of two detections in reach, the one nearest the unit's peak depth is the own one, though later in time."""
    claimed_by, near = pair_detections_to_planted(
        np.array([1.0, 1.0002, 1.0003]),
        np.array([1040.0, 1000.0, 1300.0]),  # 1300 um is outside the radius
        np.array([1.0]),
        np.array([1000.0]),
        TOL_S,
    )
    np.testing.assert_array_equal(claimed_by, [-1, 0, -1])
    np.testing.assert_array_equal(
        near, [True, True, False]
    )  # the 1040 um one is a second detection


def test_two_spikes_claiming_one_detection_give_it_to_the_nearer_in_depth():
    claimed_by, _ = pair_detections_to_planted(
        np.array([1.0]),
        np.array([1000.0]),
        np.array([0.9999, 1.0001]),
        np.array([1060.0, 1000.0]),
        TOL_S,
    )
    np.testing.assert_array_equal(claimed_by, [1])


def test_pairing_handles_few_or_no_events():
    """One detection, one planted spike, or none of either: no index errors."""
    for detections, planted in (
        ([1.0], [1.0]),
        ([1.0], []),
        ([], [1.0]),
        ([], []),
        ([1.0, 2.0], [5.0]),
    ):
        d, p = np.array(detections, float), np.array(planted, float)
        claimed_by, near = pair_detections_to_planted(
            d, np.zeros_like(d), p, np.zeros_like(p), TOL_S
        )
        assert claimed_by.shape == near.shape == d.shape
    claimed_by, near = pair_detections_to_planted(
        np.array([1.0]), np.zeros(1), np.array([1.0]), np.zeros(1), TOL_S
    )
    assert claimed_by.tolist() == [0] and near.tolist() == [True]


def test_isolation_counts_only_planted_spikes_near_in_depth():
    time = np.array([1.0, 1.0005, 2.0, 2.0005])
    depth = np.array([1000.0, 2000.0, 1000.0, 1000.0 + TRUTH_RADIUS_UM])
    np.testing.assert_array_equal(isolated_spikes(time, depth, 1e-3), [True, True, False, False])
    assert isolated_spikes(np.zeros(0), np.zeros(0), 1e-3).shape == (0,)


def test_near_pairs_takes_the_window_and_radius_inclusive():
    a, b = near_pairs(
        np.array([1.0, 3.0]),
        np.array([0.0, 0.0]),
        np.array([1.5, 0.5, 1.2, 3.0]),  # unsorted on purpose
        np.array([10.0, 10.0, 10.1, 0.0]),
        (-0.5, 0.5),
        radius_um=10.0,
    )
    assert list(zip(a.tolist(), b.tolist(), strict=True)) == [(0, 1), (0, 0), (1, 3)]


def test_read_planted_reads_sorted_and_unsorted_units(tmp_path):
    nwb = tmp_path / "toy.nwb"
    with h5py.File(nwb, "w") as f:
        f["units/id"] = np.array([7, 9])
        f["units/spike_times"] = np.array([1.0, 3.0, 2.0])
        f["units/spike_times_index"] = np.array([2, 3])
        f["units/peak_y_um"] = np.array([1000.0, 1500.0])
        table = "processing/ground_truth/unsorted_units"
        f[f"{table}/id"] = np.array([100])
        f[f"{table}/spike_times"] = np.array([1.5, 2.5])
        f[f"{table}/spike_times_index"] = np.array([2])
        f[f"{table}/peak_y_um"] = np.array([300.0])
    planted = read_planted(nwb)
    np.testing.assert_array_equal(planted.time, [1.0, 1.5, 2.0, 2.5, 3.0])
    np.testing.assert_array_equal(planted.unit_id[planted.unit], [7, 100, 9, 100, 7])
    np.testing.assert_array_equal(planted.depth_um, [1000.0, 300.0, 1500.0, 300.0, 1000.0])
    np.testing.assert_array_equal(planted.is_sorted, [True, False, True, False, True])


def test_planted_spikes_without_units_is_empty():
    planted = planted_spikes([], [], [], [])
    assert planted.time.shape == planted.depth_um.shape == (0,)
