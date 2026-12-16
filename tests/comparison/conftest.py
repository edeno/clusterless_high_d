"""Simulated clusterless recordings for the comparison tests (no Spyglass, no real data)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from clusterless_high_d.comparison.data import (
    ClusterlessRecording,
    HeldOutSplit,
    build_recording,
    overlaps_interval,
)

BIN = 0.002


def simulate_session(
    seed: int = 0,
    duration: float = 120.0,
    n_electrodes: int = 2,
    n_units: int = 3,
    n_features: int = 4,
) -> dict:
    """Place cells on a 0-100 cm linear track, Gaussian marks per unit.

    The animal runs back and forth at 40 cm/s. Each unit has a Gaussian place
    field plus a 2 Hz floor and a Gaussian mark cloud; spike times are jittered
    uniformly within their 2 ms sample so they are not aligned to bin centres.
    """
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, duration, BIN)
    phase = (time % 5.0) / 5.0
    x = 100.0 * np.where(phase < 0.5, 2 * phase, 2 - 2 * phase)
    speed = np.abs(np.gradient(x, BIN))
    spike_times, marks = [], []
    for _ in range(n_electrodes):
        unit_times, unit_marks = [], []
        for _ in range(n_units):
            rate = 2.0 + 30.0 * np.exp(-0.5 * ((x - rng.uniform(10, 90)) / 8.0) ** 2)
            sample = np.repeat(np.arange(time.size), rng.poisson(rate * BIN))
            unit_times.append(time[sample] + rng.uniform(-BIN / 2, BIN / 2, sample.size))
            unit_marks.append(
                rng.uniform(60, 200, n_features) + rng.normal(0, 10, (sample.size, n_features))
            )
        order = np.argsort(np.concatenate(unit_times))
        spike_times.append(np.concatenate(unit_times)[order])
        marks.append(np.concatenate(unit_marks)[order])
    return {"time": time, "x": x, "speed": speed, "spike_times": spike_times, "marks": marks}


def recording_from_session(session: dict, name: str = "simulated") -> ClusterlessRecording:
    n_features = session["marks"][0].shape[1]
    return build_recording(
        name=name,
        position_time=session["time"],
        position=session["x"],
        speed=session["speed"],
        spike_times=session["spike_times"],
        marks=session["marks"],
        bin_seconds=BIN,
        environment={"place_bin_size": 2.0},
        contact_positions=[np.column_stack([np.zeros(n_features), 20.0 * np.arange(n_features)])]
        * len(session["marks"]),
        noise_covariances=[100.0 * np.eye(n_features)] * len(session["marks"]),
    )


def write_cache_npz(session: dict, directory: Path) -> dict[str, str]:
    """Write a session in the ``clusterless_cache_npz`` format; returns the file paths."""
    n = len(session["spike_times"])
    n_features = session["marks"][0].shape[1]
    cache = directory / "cache.npz"
    np.savez(
        cache,
        time=session["time"],
        xy=session["x"][:, None],
        speed=session["speed"],
        sort_groups=np.arange(n) * 2,
        **{f"times_{i}": s for i, s in enumerate(session["spike_times"])},
        **{f"marks_{i}": m.astype(np.float32) for i, m in enumerate(session["marks"])},
    )
    geometry = directory / "geometry.json"
    geometry.write_text(
        json.dumps(
            {
                str(2 * i): {"recording_locations": [[0.0, 20.0 * c] for c in range(n_features)]}
                for i in range(n)
            }
        )
    )
    noise = directory / "noise.npz"
    np.savez(
        noise,
        sort_groups=np.arange(n) * 2,
        **{f"noise_cov_{i}": 100.0 * np.eye(n_features) for i in range(n)},
    )
    return {"cache": str(cache), "geometry": str(geometry), "noise": str(noise)}


@pytest.fixture(scope="session")
def session() -> dict:
    return simulate_session()


@pytest.fixture(scope="session")
def recording(session) -> ClusterlessRecording:
    return recording_from_session(session)


@pytest.fixture(scope="session")
def split(recording) -> HeldOutSplit:
    return HeldOutSplit.from_recording(recording, fold=1)


def with_gaps(recording: ClusterlessRecording, gaps: list) -> ClusterlessRecording:
    """The recording with its gaps declared. Its spikes there stay, as an artifact's would."""
    missing = overlaps_interval(recording.time, recording.bin_seconds, gaps)
    return dataclasses.replace(recording, is_observed=~missing)


@pytest.fixture(scope="session")
def gapped(recording) -> ClusterlessRecording:
    """Two gaps inside fold 1, which is 24 to 48 s."""
    return with_gaps(recording, [(30.0, 31.0), (40.0, 40.5)])


@pytest.fixture(scope="session")
def gapped_split(gapped) -> HeldOutSplit:
    return HeldOutSplit.from_recording(gapped, fold=1)


@pytest.fixture(scope="session")
def mark_glm(recording, split):
    """A fitted 3-component mark GLM detector on fold 1."""
    from clusterless_high_d.comparison.candidates import parse_candidate
    from clusterless_high_d.comparison.scoring import fit_detector

    detector, _ = fit_detector(parse_candidate("markglm:3"), recording, split)
    return detector
