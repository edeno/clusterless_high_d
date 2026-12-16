"""Decode grid, held-out splits and the dataset registry."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import yaml

from clusterless_high_d.comparison.data import (
    HeldOutSplit,
    build_recording,
    load_recording,
)

from .conftest import BIN, write_cache_npz


class TestGrid:
    def test_grid_rule(self):
        position_time = np.array([0.0, 0.5, 1.0])
        recording = build_recording(
            name="x",
            position_time=position_time,
            position=np.array([0.0, 10.0, 20.0]),
            speed=np.array([20.0, 20.0, 20.0]),
            spike_times=[np.array([-0.001, 0.0, 0.5, 0.998, 0.999, 1.0])],
            marks=[np.arange(6.0)[:, None]],
            bin_seconds=BIN,
            environment={"place_bin_size": 2.0},
        )
        assert recording.time[0] == 0.0 and recording.time.size == 500
        assert np.allclose(recording.position[:, 0], 20.0 * recording.time)
        # kept: [time[0], time[-1] + bin/2) = [0, 0.999)
        assert np.array_equal(recording.spike_times[0], [0.0, 0.5, 0.998])
        assert np.array_equal(recording.marks[0][:, 0], [1.0, 2.0, 3.0])

    def test_shape_checks(self, session):
        kwargs = {
            "name": "x",
            "position_time": session["time"],
            "position": session["x"],
            "speed": session["speed"],
            "spike_times": session["spike_times"],
            "marks": session["marks"],
            "bin_seconds": BIN,
            "environment": {"place_bin_size": 2.0},
        }
        with pytest.raises(ValueError, match="contacts per electrode"):
            build_recording(**kwargs, contact_positions=[np.zeros((3, 2))] * 2)
        with pytest.raises(ValueError, match="noise covariance"):
            build_recording(**kwargs, noise_covariances=[np.eye(3)] * 2)

    def test_fingerprint_tracks_data(self, recording):
        assert recording.fingerprint() == replace(recording).fingerprint()
        marks = [m.copy() for m in recording.marks]
        marks[1][0, 0] += 1e-9
        assert replace(recording, marks=marks).fingerprint() != recording.fingerprint()


class TestHeldOutSplit:
    @pytest.mark.parametrize("fold", range(5))
    def test_training_and_held_out_spikes_are_disjoint_and_complete(self, recording, fold):
        split = HeldOutSplit.from_recording(recording, fold)
        assert len(split.runs) == 1
        training = split.training_spikes(recording)
        n_held = 0
        for run in split.runs:
            start, stop = split.run_bounds(recording, run)
            times, marks = split.run_spikes(recording, run)
            for e, (t, m) in enumerate(zip(times, marks, strict=True)):
                assert np.all((t >= start) & (t < stop))
                assert m.shape == (t.size, recording.marks[e].shape[1])
                in_run = np.isin(recording.spike_times[e], t)
                # spikes predicted in a held-out run are never training spikes
                assert not np.any(training[e] & in_run)
                n_held += t.size
        # every spike is either a training spike or predicted in a held-out run
        n_training = sum(t.sum() for t in training)
        assert n_training + n_held == sum(s.size for s in recording.spike_times)
        assert n_held == split.n_held_spikes(recording)
        assert np.isclose(split.held_seconds + split.training_seconds, recording.time.size * BIN)

    def test_interleaved_runs(self, recording):
        split = HeldOutSplit.from_recording(recording, 2, scheme="interleaved", chunk_seconds=6.0)
        assert len(split.runs) == 4
        assert all(np.all(np.diff(r) == 1) for r in split.runs)

    def test_fold_out_of_range(self, recording):
        with pytest.raises(ValueError, match="outside"):
            HeldOutSplit.from_recording(recording, 5)


class TestRegistry:
    def test_cache_npz_loader(self, session, tmp_path):
        paths = write_cache_npz(session, tmp_path)
        registry = tmp_path / "datasets.yaml"
        registry.write_text(
            yaml.safe_dump(
                {
                    "sim": {
                        "loader": "clusterless_cache_npz",
                        "bin_seconds": BIN,
                        "place_bin_size": 2.0,
                        **paths,
                    }
                }
            )
        )
        recording = load_recording("sim", registry)
        assert recording.n_electrodes == 2
        assert recording.contact_positions[1].shape == (4, 2)
        assert np.array_equal(recording.noise_covariances[0], 100.0 * np.eye(4))
        assert set(recording.sources) == set(paths.values())
        assert all(len(h) == 64 for h in recording.sources.values())
        assert recording.marks[0].dtype == np.float64

    def test_noise_order_is_checked(self, session, tmp_path):
        paths = write_cache_npz(session, tmp_path)
        np.savez(
            paths["noise"],
            sort_groups=np.array([2, 0]),
            noise_cov_0=np.eye(4),
            noise_cov_1=np.eye(4),
        )
        registry = tmp_path / "datasets.yaml"
        registry.write_text(
            yaml.safe_dump(
                {
                    "sim": {
                        "loader": "clusterless_cache_npz",
                        "bin_seconds": BIN,
                        "place_bin_size": 2.0,
                        **paths,
                    }
                }
            )
        )
        with pytest.raises(ValueError, match="noise file sort groups"):
            load_recording("sim", registry)

    def test_unknown_dataset_and_loader(self, tmp_path):
        registry = tmp_path / "datasets.yaml"
        registry.write_text(yaml.safe_dump({"a": {"loader": "nope"}}))
        with pytest.raises(KeyError, match="not in"):
            load_recording("b", registry)
        with pytest.raises(KeyError, match="loader"):
            load_recording("a", registry)


def test_spike_bins_do_not_drift_at_clock_times():
    start = 1_764_798_338.0  # a float64 grid is spaced 2.00009 ms here
    tracked = np.arange(start, start + 600, 0.02)
    spikes = np.sort(np.random.default_rng(0).uniform(start, start + 599, 2000))
    recording = build_recording(
        name="x",
        position_time=tracked,
        position=np.zeros(tracked.size),
        speed=np.zeros(tracked.size),
        spike_times=[spikes],
        marks=[np.zeros((spikes.size, 1))],
        bin_seconds=BIN,
        environment={"place_bin_size": 2.0},
    )
    split = HeldOutSplit.from_recording(recording, 0)
    (bins,) = split.spike_bins(recording)
    assert np.abs(recording.time[bins] - recording.spike_times[0]).max() < 0.51 * BIN
    in_runs = sum(len(split.run_spikes(recording, run)[0][0]) for run in split.runs)
    assert in_runs == (~split.training_spikes(recording)[0]).sum()


class TestPositionAndFeatures:
    def test_nearest_interpolation_takes_tracked_samples(self):
        kwargs = {
            "name": "x",
            "position_time": np.array([0.0, 0.02, 0.04, 0.06]),
            "position": np.array([398.0, 400.0, 0.0, 2.0]),
            "speed": np.array([1.0, 2.0, 3.0, 4.0]),
            "spike_times": [np.array([0.01])],
            "marks": [np.zeros((1, 1))],
            "bin_seconds": BIN,
            "environment": {"place_bin_size": 2.0},
        }
        linear = build_recording(**kwargs).position[:, 0]
        nearest = build_recording(**kwargs, position_interpolation="nearest")
        assert np.any((linear > 50) & (linear < 350))  # places the animal never was
        assert np.all(np.isin(nearest.position[:, 0], [398.0, 400.0, 0.0, 2.0]))
        assert np.all(np.isin(nearest.speed, [1.0, 2.0, 3.0, 4.0]))
        with pytest.raises(ValueError, match="not linear/nearest"):
            build_recording(**kwargs, position_interpolation="cubic")

    def _registry(self, session, tmp_path, **features):
        paths = write_cache_npz(session, tmp_path)
        registry = tmp_path / "datasets.yaml"
        entry = {"loader": "clusterless_cache_npz", "bin_seconds": BIN, "place_bin_size": 2.0}
        registry.write_text(yaml.safe_dump({"toy": {**entry, **paths}}))
        path = tmp_path / "features.npz"
        arrays = {f"extra_{i}": m[:, :2] for i, m in enumerate(session["marks"])}
        arrays |= {f"noise_{i}": np.eye(2) for i in range(len(session["marks"]))}
        np.savez(path, **{**arrays, "fold": 1, "n_folds": 5, "scheme": "blocked", **features})
        return registry, str(path)

    def test_features_replace_marks_and_noise(self, session, tmp_path):
        registry, features = self._registry(session, tmp_path)
        plain = load_recording("toy", registry)
        fitted = load_recording("toy", registry, features=features)
        np.testing.assert_allclose(fitted.marks[0], plain.marks[0][:, :2], rtol=1e-6)
        np.testing.assert_array_equal(fitted.noise_covariances[0], np.eye(2))
        assert fitted.contact_positions is None
        assert features in fitted.sources

    def test_features_of_another_fold_are_refused(self, session, tmp_path):
        registry, features = self._registry(session, tmp_path)
        fitted = load_recording("toy", registry, features=features)
        assert HeldOutSplit.from_recording(fitted, 1).fold == 1
        with pytest.raises(ValueError, match="include held-out spikes"):
            HeldOutSplit.from_recording(fitted, 2)

    def test_misaligned_features_are_refused(self, session, tmp_path):
        short = session["marks"][0][:-1, :2]
        registry, features = self._registry(session, tmp_path, extra_0=short)
        with pytest.raises(ValueError, match="feature rows"):
            load_recording("toy", registry, features=features)

    def test_features_with_one_file_per_fold(self, session, tmp_path):
        registry, path = self._registry(session, tmp_path)
        arrays = {k: v for k, v in np.load(path).items() if k.startswith(("extra", "noise"))}
        np.savez(tmp_path / "pca_f3.npz", **arrays)  # does not record its fold
        template = str(tmp_path / "pca_f{fold}.npz")
        kwargs = {"features": template, "n_features": 1, "feature_folds": [5, "blocked"]}
        recording = load_recording("toy", registry, fold=3, **kwargs)
        assert recording.marks[0].shape[1] == 1
        assert recording.noise_covariances[0].shape == (1, 1)
        assert recording.feature_split == (3, 5, "blocked")
        with pytest.raises(ValueError, match="which fold"):
            load_recording("toy", registry, **kwargs)
        with pytest.raises(ValueError, match="which training spikes"):
            load_recording("toy", registry, fold=3, features=template)

    def test_sort_groups_keeps_the_named_electrodes(self, session, tmp_path):
        registry, features = self._registry(session, tmp_path)
        everything = load_recording("toy", registry)
        for kwargs in ({}, {"features": features}):
            kept = load_recording("toy", registry, sort_groups=[2], **kwargs)
            assert kept.electrode_ids == [2]
            np.testing.assert_array_equal(kept.spike_times[0], everything.spike_times[1])
            assert len(kept.marks[0]) == len(everything.marks[1])
        with pytest.raises(ValueError, match="no sort groups"):
            load_recording("toy", registry, sort_groups=[7])


class TestGaps:
    GAPS = [(30.0, 31.0), (55.001, 55.002), (100.0, 110.0)]

    def _recording(self, session, **kwargs):
        return build_recording(
            name="x",
            position_time=session["time"],
            position=session["x"],
            speed=session["speed"],
            spike_times=session["spike_times"],
            marks=session["marks"],
            bin_seconds=BIN,
            environment={"place_bin_size": 2.0},
            **kwargs,
        )

    def test_gap_bins_neither_train_nor_are_held_out(self, session):
        recording = self._recording(session, gaps=self.GAPS)
        unobserved = ~recording.is_observed
        assert unobserved.sum() * BIN == pytest.approx(11.0, abs=0.02)
        assert recording.fingerprint() != self._recording(session).fingerprint()
        split = HeldOutSplit.from_recording(recording, 1)  # 24 to 48 s
        assert not (split.is_held & split.is_training).any()
        np.testing.assert_array_equal(split.is_held | split.is_training, recording.is_observed)
        assert len(split.runs) == 1  # decoded straight through, with the gap marked missing
        assert split.held_seconds == pytest.approx(23.0, abs=0.02)
        for times, trains in zip(
            recording.spike_times, split.training_spikes(recording), strict=True
        ):
            assert not np.any((times[trains] > 100.01) & (times[trains] < 109.99))
            assert np.any(trains)
        for run in split.runs:
            for times in split.run_spikes(recording, run)[0]:
                assert not np.any((times > 30.0) & (times < 31.0))

    def test_lost_tracking_is_a_gap_only_when_asked(self, session):
        kept = (session["time"] < 30) | (session["time"] > 32)
        lost = {**session, **{k: session[k][kept] for k in ("time", "x", "speed")}}
        assert self._recording(lost).is_observed is None
        recording = self._recording(lost, max_tracking_gap=0.25)
        assert (~recording.is_observed).sum() * BIN == pytest.approx(2.0, abs=0.02)

    def test_cache_gaps_and_artifacts_are_read(self, session, tmp_path):
        paths = write_cache_npz(session, tmp_path)
        cache = dict(np.load(paths["cache"]))
        np.savez(paths["cache"], **cache, recording_gaps=np.array([[30.0, 31.0]]))
        artifacts = tmp_path / "artifacts.npz"
        np.savez(artifacts, artifact_intervals_all=np.array([[30.5, 32.0]]))
        entry = {"loader": "clusterless_cache_npz", "bin_seconds": BIN, "place_bin_size": 2.0}
        registry = tmp_path / "datasets.yaml"
        registry.write_text(yaml.safe_dump({"toy": {**entry, **paths}}))
        gaps_only = load_recording("toy", registry)
        both = load_recording("toy", registry, artifacts=str(artifacts))
        assert (~gaps_only.is_observed).sum() * BIN == pytest.approx(1.0, abs=0.01)
        assert (~both.is_observed).sum() * BIN == pytest.approx(2.0, abs=0.01)

    def test_a_fold_that_is_all_gap_is_refused(self, session):
        recording = self._recording(session, gaps=[(23.0, 49.0)])
        with pytest.raises(ValueError, match="no observed time"):
            HeldOutSplit.from_recording(recording, 1)
