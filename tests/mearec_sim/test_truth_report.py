"""The truth report's numbers on a toy run directory whose answers are known by hand."""

import importlib.util
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

SCRIPT = Path(__file__).parents[2] / "scripts" / "sim_truth_report.py"
FS = 30_000.0


def _write_det(path, detections, locations, **extra):
    times = np.array([t for t, _ in detections])
    np.savez(
        path,
        time=times,
        peak_channel=np.array([c for _, c in detections]),
        peak_amp=np.full(len(detections), -100.0),
        all_channel_ids=np.arange(100, 100 + len(locations)),
        all_channel_locations=np.array(locations, float),
        **extra,
    )


def _load_script():
    spec = importlib.util.spec_from_file_location("sim_truth_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Planted spikes (s). Unit id 7: 1, 2, 3, 4; unit id 9: 2.0004 (0.4 ms after unit 7's 2.0), 5.
UNIT_SPIKES = {7: [1.0, 2.0, 3.0, 4.0], 9: [2.0004, 5.0]}
# Detections on the one stream as (time, peak channel index into CHANNEL_IDS): 1.0 once; 2.0 and 2.0002 on one
# channel for the pair of planted spikes at 2.0 / 2.0004 (a duplicate, but a second planted spike within 1 ms is
# nearby, so not isolated); 3.0 on channel 0 and 3.0001 on channel 1 for the isolated planted spike at 3.0 (a
# cross-channel pair: not a duplicate); 4.0 and 4.0002 on one channel for the isolated planted spike at 4.0 (a
# same-channel duplicate); 5.0 once.
DETECTIONS = [
    (1.0, 0),
    (2.0, 0),
    (2.0002, 0),
    (3.0, 0),
    (3.0001, 1),
    (4.0, 1),
    (4.0002, 1),
    (5.0, 0),
]
CHANNEL_IDS = np.array([100, 101])
# Real session's detections for the multiplicity: channel 2 is at y = 3000 um (outside the range); -1.0 and
# -0.9999 are before the window.
REAL = [(-1.0, 0), (-0.9999, 0), (0.0, 0), (0.0003, 0), (1.0, 0), (1.0002, 2)]
# Clips: the window of 2.0 holds the planted 2.0004 (+0.4 ms, inside [-0.467, +0.433] ms); 3.0 and 3.0001 are
# each other's detection but have one planted spike.
CLIPS = [1.0, 2.0, 3.0, 3.0001, 5.0]


@pytest.fixture
def toy_run(tmp_path):
    sim = tmp_path / "sim"
    run = tmp_path / "run"
    (run / "work").mkdir(parents=True)
    sim.mkdir()
    nwb = sim / "toy.nwb"
    ids = np.array([7, 9])
    spikes = [np.array(UNIT_SPIKES[i]) for i in ids]
    with h5py.File(nwb, "w") as f:
        f["units/id"] = ids
        f["units/spike_times"] = np.concatenate(spikes)
        f["units/spike_times_index"] = np.cumsum([len(s) for s in spikes])
        f["units/peak_y_um"] = np.array([1000.0, 1000.0])
    unit = lambda i, y, amp: {  # noqa: E731
        "unit_id": i,
        "peak_y_um": y,
        "derived_peak_y_um": y + 20.0,
        "amp_uv": amp,
        "derived_peak_amp_uv": amp,
    }
    (sim / "manifest.json").write_text(
        json.dumps(
            {
                "config": {
                    "y_range_um": [1000.0, 1640.0],
                    "inputs": {"extraction_work_dir": str(tmp_path / "real_work")},
                },
                "units": [unit(7, 1000.0, 150.0), unit(9, 1000.0, 60.0)],
                "noise": {"calibration": {"target_per_channel_sd_uv": {"100": 10.0, "101": 10.0}}},
            }
        )
    )
    (run / "spec.yaml").write_text(yaml.safe_dump({"recording": {"raw_nwb": str(nwb)}}))
    (run / "resolved.json").write_text(json.dumps({"groups": [{"fs": FS}]}))
    np.savez(run / "position.npz", time=np.linspace(0.0, 6.0, 301))
    _write_det(
        run / "work" / "sg1_det.npz",
        DETECTIONS,
        [[0, 1000], [0, 1020]],
        channel_ids=CHANNEL_IDS,
        cov_ch60=np.diag([10.5**2, 12.0**2]),
    )
    (tmp_path / "real_work").mkdir()
    _write_det(tmp_path / "real_work" / "sg4_det.npz", REAL, [[0, 1000], [0, 1020], [0, 3000]])
    np.savez(
        run / "cache_thr60.npz",
        sort_groups=np.array([1]),
        times_0=np.array(CLIPS),
        channel_ids_0=CHANNEL_IDS,
        contact_locations_0=np.array([[0, 1000], [0, 1020]], float),
        peak_channel_id_0=np.array([100, 100, 100, 101, 100]),
    )
    row = lambda u, n, **kw: {"unit": u, "n_spikes": n, **kw}  # noqa: E731
    (run / "compare_sorted.json").write_text(
        json.dumps({"units": [row(0, 4, found_low=0.5), row(1, 2, found_low=1.0)]})
    )
    (run / "unit_match_by_channel.json").write_text(
        json.dumps(
            {
                "units": [
                    row(0, 4, peak_y_um=1020.0, avg_amp_uv=160.0, found_thr60=0.75),
                    row(1, 2, peak_y_um=1100.0, avg_amp_uv=40.0, found_thr60=1.0),
                ]
            }
        )
    )
    return run


def test_truth_report_fields(toy_run):
    report = _load_script().build_report(toy_run)

    recall = report["recall"]["compare_sorted_found_low"]
    assert recall["all_units"]["recall"] == pytest.approx((4 * 0.5 + 2 * 1.0) / 6)
    assert recall["units_ge_100_uv"] == {"n_units": 1, "n_spikes": 4, "recall": 0.5}
    assert report["recall"]["unit_match_found_thr60"]["units_ge_100_uv"]["recall"] == 0.75

    first, second = report["units"]
    assert (first["unit_id"], second["unit_id"]) == (7, 9)
    assert first["depth_error_um"] == 20.0 and first["depth_ok"]  # the bound is inclusive
    assert first["amp_relative_error"] == pytest.approx(160 / 150 - 1) and first["amp_ok"]
    assert first["depth_error_vs_derived_um"] == 0.0
    assert second["depth_error_um"] == 100.0 and not second["depth_ok"]
    assert second["amp_relative_error"] == pytest.approx(40 / 60 - 1) and not second["amp_ok"]
    assert report["unit_checks"] == {
        "depth": {"n": 2, "n_ok": 1},
        "amplitude": {"n": 2, "n_ok": 1},
    }

    noise = report["noise"]
    assert noise["per_channel"]["100"]["relative_error"] == pytest.approx(0.05)
    assert noise["per_channel"]["101"]["relative_error"] == pytest.approx(0.2)
    assert noise["median_measured_sd_uv"] == pytest.approx(11.25)
    assert noise["max_abs_relative_error"] == pytest.approx(0.2)
    assert noise["n_channels_outside_tol"] == 1

    # planted 2.0 and 2.0004 both see the duplicate pair on one channel, but a planted spike within 1 ms is near;
    # planted 3.0 has detections on two channels (not counted); planted 4.0 is isolated with a same-channel pair
    doubles = report["double_detections"]
    assert doubles["same_channel"] == 3
    assert doubles["same_channel_isolated"] == 1
    assert "hard_check_passed" not in doubles  # a measurement, no pass/fail
    assert doubles["per_stream"]["1"]["any_channel_twice_or_more"] == 4
    assert doubles["per_stream"]["1"]["max_detections_within_tol"] == 2

    # simulated: 8 detections, followed within 0.5 ms: 2.0, 3.0, 4.0 -> 3/8. real: the 3 in the window and range
    # (0.0, 0.0003, 1.0), of which 0.0 is followed -> 1/3
    multiplicity = report["detection_multiplicity"]
    assert multiplicity["simulated"]["n_detections"] == 8
    assert multiplicity["simulated"]["fraction_followed"] == pytest.approx(3 / 8)
    assert multiplicity["real"]["n_detections"] == 3
    assert multiplicity["real"]["fraction_followed"] == pytest.approx(1 / 3)

    overlap = report["clip_overlap"]
    assert overlap["n_clips"] == 5
    assert overlap["window_samples"] == [-14, 13]
    assert overlap["fraction_with_other_planted_spike"] == pytest.approx(1 / 5)
    assert overlap["fraction_with_other_detection_same_stream"] == pytest.approx(2 / 5)

    assert report["provenance"]["clusterless_high_d"]
    assert len(report["provenance"]["manifest"]) == 64  # SHA-256 of the manifest


def test_isolated_same_channel_count_drops_with_the_isolated_duplicate(toy_run):
    """Dropping the duplicate of the isolated spike zeroes the isolated count; the non-isolated pair stays counted."""
    det = toy_run / "work" / "sg1_det.npz"
    with np.load(det) as z:
        arrays = dict(z)
    keep = arrays["time"] != 4.0002
    for name in ("time", "peak_channel", "peak_amp"):
        arrays[name] = arrays[name][keep]
    np.savez(det, **arrays)
    doubles = _load_script().build_report(toy_run)["double_detections"]
    assert doubles["same_channel"] == 2
    assert doubles["same_channel_isolated"] == 0


def _load_duplicate_script():
    sys.path.insert(
        0, str(SCRIPT.parent)
    )  # the script imports sim_truth_report from its own directory
    try:
        spec = importlib.util.spec_from_file_location(
            "sim_duplicate_report", SCRIPT.with_name("sim_duplicate_report.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def test_same_channel_pairs_counts_only_close_same_channel_pairs():
    """A same-channel pair within 0.5 ms is counted with its gap and amplitude ratio; other pairs are not."""
    module = _load_duplicate_script()
    time = np.array([1.0, 1.0003, 2.0, 2.0002, 3.0, 3.0007])
    channel = np.array([5, 5, 5, 6, 7, 7])  # 2.0002 is on another channel; 3.0007 is 0.7 ms later
    amp = np.array([-100.0, -50.0, -80.0, -90.0, -70.0, -70.0])
    first, second, gap_ms, ratio = module.same_channel_pairs(time, channel, amp)
    assert (first.tolist(), second.tolist()) == ([0], [1])
    np.testing.assert_allclose(gap_ms, [0.3], atol=1e-6)
    np.testing.assert_allclose(ratio, [0.5])


def test_rates_excludes_detections_outside_the_window_and_depth_range(tmp_path):
    """Pairs per 1,000 detections count only detections in the window whose peak channel is in the range."""
    detections = [
        (1.0, 0, -100.0), (1.00025, 0, -50.0),  # same-channel pair, gap 0.25 ms, ratio 0.5: counted
        (2.0, 0, -80.0), (2.0002, 1, -90.0),  # two channels: not a same-channel pair
        (3.0, 2, -70.0), (3.0002, 2, -70.0),  # channel 2 is at y = 3000 um: out of range
        (-1.0, 0, -60.0), (-0.9998, 0, -60.0),  # before the window
        (4.0, 1, -90.0), (4.00035, 1, -45.0),  # pair, gap 0.35 ms, ratio 0.5: counted
    ]  # fmt: skip
    t, c, a = (np.array(x) for x in zip(*detections, strict=True))
    np.savez(
        tmp_path / "sg1_det.npz",
        time=t,
        peak_channel=c,
        peak_amp=a,
        all_channel_ids=np.array([100, 101, 102]),
        all_channel_locations=np.array([[0, 1000], [0, 1020], [0, 3000]], float),
    )
    result = _load_duplicate_script().rates(tmp_path, (0.0, 6.0), (1000.0, 1640.0))
    assert result["n_detections"] == 6  # 1.0, 1.00025, 2.0, 2.0002, 4.0, 4.00035
    assert result["pairs"] == 2
    assert result["pairs_per_1000_detections"] == pytest.approx(1000 * 2 / 6)
    assert result["gap_hist_ms"] == {
        "0.0-0.1": 0,
        "0.1-0.2": 0,
        "0.2-0.3": 1,
        "0.3-0.4": 1,
        "0.4-0.5": 0,
    }
    assert result["median_second_to_first_amplitude"] == pytest.approx(0.5)


def test_attribute_matches_the_isolated_same_channel_count(toy_run):
    """The attribution's isolated duplicates equal double_detections' count, and are grouped by template."""
    from clusterless_high_d.mearec_sim.truth import read_planted

    module = _load_duplicate_script()
    nwb = yaml.safe_load((toy_run / "spec.yaml").read_text())["recording"]["raw_nwb"]
    result = module.attribute(toy_run, read_planted(nwb), (0.0, 6.0), {7: 25, 9: 3})
    counted = _load_script().build_report(toy_run)["double_detections"]["same_channel_isolated"]
    assert result["isolated_duplicates"] == counted == 1
    assert (
        result["isolated_planted_spikes"] == 4
    )  # 1.0, 3.0, 4.0, 5.0; 2.0 and 2.0004 are within 1 ms
    top = {r["template_index"]: r for r in result["top_templates"]}
    assert (top[25]["duplicates"], top[25]["isolated_spikes"], top[25]["n_units"]) == (1, 3, 1)
    assert (top[3]["duplicates"], top[3]["isolated_spikes"]) == (0, 1)
    assert top[25]["share_of_duplicates"] == 1.0
    assert result["top_units"][0] == {
        "unit_id": 7,
        "duplicates": 1,
        "isolated_spikes": 3,
        "per_spike": 1 / 3,
    }


def _planted(spikes, depths, kinds=None):
    from clusterless_high_d.mearec_sim.truth import planted_spikes

    return planted_spikes(
        [np.array(s, float) for s in spikes],
        np.arange(len(spikes)),
        kinds or ["sorted"] * len(spikes),
        depths,
    )


def test_a_distant_unit_neither_breaks_isolation_nor_adds_doubles():
    """Unit 1 at 3,000 um fires 0.4 ms after unit 0's spike at 4.0, which has a same-channel double at 1,000 um."""
    module = _load_script()
    streams = {1: (np.array([4.0, 4.0002]), np.array([101, 101]), np.array([1000.0, 1000.0]))}
    planted = _planted([[4.0], [4.0004]], [1000.0, 3000.0])
    doubles = module.double_detections(streams, planted, (0.0, 6.0))
    assert (doubles["same_channel"], doubles["same_channel_isolated"]) == (1, 1)
    near = _planted([[4.0], [4.0004]], [1000.0, 1050.0])  # the same spike 50 um away is a neighbour
    doubles = module.double_detections(streams, near, (0.0, 6.0))
    assert (doubles["same_channel"], doubles["same_channel_isolated"]) == (2, 0)


def test_a_spike_doubled_on_two_streams_counts_once():
    module = _load_script()
    pair = (np.array([4.0, 4.0002]), np.array([101, 101]), np.array([1000.0, 1000.0]))
    streams = {1: pair, 2: (pair[0], np.array([102, 102]), np.array([1000.0, 1000.0]))}
    doubles = module.double_detections(streams, _planted([[4.0]], [1000.0]), (0.0, 6.0))
    assert doubles["same_channel"] == doubles["same_channel_isolated"] == 1
    assert [r["same_channel"] for r in doubles["per_stream"].values()] == [1, 1]


def test_clip_overlap_counts_another_spike_when_the_own_one_is_just_past_the_clip():
    """The own spike (nearest, 13.5 samples after) is outside the clip; another unit's at -13.9 is inside it."""
    module = _load_script()
    clip = (np.array([10.0]), np.array([1000.0]))
    planted = _planted([[10.0 + 13.5 / FS], [10.0 - 13.9 / FS]], [1000.0, 1000.0])
    overlap = module.clip_overlap({1: clip}, planted, FS)
    assert overlap["fraction_with_other_planted_spike"] == 1.0
    distant = _planted([[10.0 + 13.5 / FS], [10.0 - 13.9 / FS]], [1000.0, 2000.0])
    assert module.clip_overlap({1: clip}, distant, FS)["fraction_with_other_planted_spike"] == 0.0


def test_clip_overlap_with_no_planted_spikes():
    overlap = _load_script().clip_overlap(
        {1: (np.array([1.0, 1.0001]), np.array([1000.0, 1000.0]))}, _planted([], []), FS
    )
    assert overlap["fraction_with_other_planted_spike"] == 0.0
    assert overlap["fraction_with_other_detection_same_stream"] == 1.0


def test_unsorted_units_count_as_planted_neighbours(toy_run):
    """An unsorted unit firing next to the isolated spike at 4.0 makes it not isolated."""
    spec = yaml.safe_load((toy_run / "spec.yaml").read_text())
    with h5py.File(spec["recording"]["raw_nwb"], "a") as f:
        table = "processing/ground_truth/unsorted_units"
        f[f"{table}/id"] = np.array([50])
        f[f"{table}/spike_times"] = np.array([4.0008])
        f[f"{table}/spike_times_index"] = np.array([1])
        f[f"{table}/peak_y_um"] = np.array([1010.0])
    doubles = _load_script().build_report(toy_run)["double_detections"]
    assert doubles["same_channel_isolated"] == 0


def test_template_lobes_finds_a_second_trough_on_the_peak_channel():
    """A second negative lobe 0.25 ms after the trough is a local minimum in the window; one trough alone has none."""
    module = _load_duplicate_script()
    t = np.arange(90) / FS

    def bump(centre_s, width_s):
        return np.exp(-0.5 * ((t - centre_s) / width_s) ** 2)

    templates = np.zeros((2, 3, 90))
    templates[:, 0] = -20 * bump(1e-3, 1e-4)
    templates[:, 2] = 10 * bump(1e-3, 1e-4)
    templates[:, 1] = -100 * bump(1e-3, 1e-4)
    templates[0, 1] -= 40 * bump(1.25e-3, 5e-5)
    two, one = module.template_lobes(templates, [0, 1], FS)
    assert two["peak_channel"] == one["peak_channel"] == 1
    (minimum,) = two["local_minima_in_window"]
    assert abs(minimum["ms_after_trough"] - 0.25) <= 1e3 / FS  # within one sample
    assert one["local_minima_in_window"] == []
