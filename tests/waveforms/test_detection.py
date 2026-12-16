"""Detection, clips and masking on small synthetic voltage."""

import numpy as np
import pytest

from clusterless_high_d.waveforms.detection import (
    detect_spikes,
    extract_clips,
    mask_distant_contacts,
)

LOCATIONS = np.column_stack([np.zeros(10), 50.0 * np.arange(10)])  # 0-450 um


def voltage(peaks, n_samples=400, seed=0):
    """Noise of SD 1 uV with one-sample dips ``{(sample, contact): value}``."""
    traces = np.random.default_rng(seed).normal(0, 1, (n_samples, len(LOCATIONS)))
    for (sample, contact), value in peaks.items():
        traces[sample, contact] = value
    return traces


def detect(traces, **kwargs):
    sample, contact = detect_spikes(
        lambda a, b: traces[a:b], len(traces), LOCATIONS, threshold=60.0, **kwargs
    )
    return list(zip(sample.tolist(), contact.tolist(), strict=True))


def test_keeps_simultaneous_spikes_of_distant_contacts():
    assert detect(voltage({(100, 1): -90, (100, 7): -80})) == [(100, 1), (100, 7)]


def test_nearby_peaks_compete_and_the_threshold_applies():
    peaks = {(100, 1): -90, (102, 2): -80, (200, 4): -70, (204, 4): -75, (300, 5): -59}
    # (102, 2) loses to (100, 1): 2 samples and 50 um away. 4 samples apart both stay.
    assert detect(voltage(peaks)) == [(100, 1), (200, 4), (204, 4)]


def test_contacts_exactly_at_the_radius_do_not_compete():
    assert detect(voltage({(100, 1): -90, (100, 3): -80}), radius_um=100.0) == [(100, 1), (100, 3)]


def test_equal_values_go_to_the_earlier_sample():
    assert detect(voltage({(100, 1): -90, (102, 1): -90})) == [(100, 1)]


@pytest.mark.parametrize("chunk", [7, 50, 399, 1000])
def test_result_does_not_depend_on_chunks_or_miss_the_ends(chunk):
    rng = np.random.default_rng(3)
    traces = rng.normal(0, 40, (400, len(LOCATIONS)))
    traces[0, 0] = traces[399, 9] = -900
    found = detect(traces, chunk=chunk)
    assert found == detect(traces, chunk=400)
    assert (0, 0) in found and (399, 9) in found


def test_clips_are_centred_on_the_spike():
    traces = voltage({(100, 1): -90, (130, 7): -80})
    clips = extract_clips(lambda a, b: traces[a:b], np.array([100, 130]), 28, 14)
    assert clips.shape == (2, 28, 10)
    np.testing.assert_allclose(clips[0], traces[86:114], rtol=1e-6)
    assert clips[1, 14, 7] == -80


@pytest.mark.parametrize("sample", [5, 395])
def test_a_truncated_clip_is_an_error(sample):
    traces = voltage({})
    with pytest.raises(ValueError, match="no full clip"):
        extract_clips(lambda a, b: traces[a:b], np.array([sample]))


def test_mask_distant_contacts():
    amplitudes = np.ones((2, 10))
    masked = mask_distant_contacts(amplitudes, np.array([0, 9]), LOCATIONS, 100.0)
    np.testing.assert_array_equal(masked[0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(masked[1], masked[0][::-1])
    clips = mask_distant_contacts(np.ones((2, 5, 10)), np.array([0, 9]), LOCATIONS, 100.0)
    np.testing.assert_array_equal(clips, np.repeat(masked[:, None], 5, axis=1))
    assert amplitudes.all()
