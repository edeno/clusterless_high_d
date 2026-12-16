"""Adding overlapping spikes to clips."""

import numpy as np
import pytest

from clusterless_high_d.waveforms.overlap import add_spikes_to_clips, added_rate, shares_clip

L, CENTRE = 28, 14
LOCATIONS = np.column_stack([np.zeros(3), [0.0, 50.0, 500.0]])


def waveform(contact):
    """A recognizable waveform, most negative on ``contact`` at the clip centre."""
    out = np.zeros((L, 3), np.float32)
    out[:, contact] = -np.arange(1, L + 1)
    out[CENTRE, contact] = -100
    return out


WAVEFORMS = np.stack([waveform(0), waveform(2)])


def add(added_sample, label, scale=1.0, sample=(1000,), contact=0):
    clips = np.repeat(waveform(contact)[None], len(sample), axis=0)
    added_sample = np.atleast_1d(added_sample)
    label = np.full(added_sample.size, label)
    return clips, *add_spikes_to_clips(
        clips, np.array(sample), added_sample, WAVEFORMS, label,
        np.full(added_sample.size, scale), LOCATIONS,
    )  # fmt: skip


def test_shares_clip_matches_a_direct_count():
    sample = np.sort(np.random.default_rng(0).integers(0, 5000, 200))
    lag = sample[None] - sample[:, None]
    direct = ((lag >= -CENTRE) & (lag < L - CENTRE)).sum(axis=1) > 1
    np.testing.assert_array_equal(shares_clip(sample), direct)
    assert 0 < direct.mean() < 1


@pytest.mark.parametrize("lag", [-27, -10, 0, 5, 27])
def test_added_spike_is_shifted_scaled_and_cut_to_the_clip(lag):
    before, after, _ = add(1000 + lag, label=1, scale=0.5)
    expected = np.zeros((L, 3))
    for t in range(L):
        if 0 <= t - lag < L:
            expected[t] = 0.5 * WAVEFORMS[1][t - lag]
    np.testing.assert_allclose(after[0] - before[0], expected)


def test_out_of_reach_spikes_change_nothing():
    before, after, has_added = add([900, 972, 1028, 1100], label=1)
    np.testing.assert_array_equal(after, before)
    assert not has_added[0]


def test_flag_counts_only_peaks_inside_the_clip():
    assert add(1013, label=1)[2][0] and add(986, label=1)[2][0]
    assert not add(1014, label=1)[2][0] and not add(985, label=1)[2][0]


def test_spikes_the_detector_would_merge_are_left_out():
    near_before, near_after, near_flag = add(1003, label=0)
    np.testing.assert_array_equal(near_after, near_before)
    assert not near_flag[0]
    assert add(1004, label=0)[2][0]  # later
    assert add(1003, label=1)[2][0]  # far along the shank


def test_several_added_spikes_sum_in_one_clip():
    before, after, _ = add([1005, 1005, 1008], label=1)
    single = [add(s, label=1)[1] - before for s in (1005, 1008)]
    np.testing.assert_allclose(after - before, 2 * single[0] + single[1])


def test_input_is_not_modified_and_order_is_checked():
    before, _, _ = add(1005, label=1)
    np.testing.assert_array_equal(before[0], waveform(0))
    with pytest.raises(ValueError, match="sorted"):
        add([1005, 1001], label=1)


def test_added_rate_reaches_the_target():
    rng = np.random.default_rng(1)
    n = 3_000_000
    sample = np.sort(rng.integers(0, n, 20_000))
    current = shares_clip(sample).mean()
    n_added = rng.poisson(added_rate(current, 0.65) * n)
    added = np.sort(rng.integers(0, n, n_added))
    clips = np.repeat(waveform(0)[None], sample.size, axis=0)
    _, has_added = add_spikes_to_clips(
        clips, sample, added, WAVEFORMS, np.ones(n_added, int), np.ones(n_added), LOCATIONS
    )
    assert (has_added | shares_clip(sample)).mean() == pytest.approx(0.65, abs=0.01)
    with pytest.raises(ValueError):
        added_rate(0.5, 0.4)
