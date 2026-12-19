"""Simulated clusterless recordings for the comparison tests, and real gio053 inputs on the lab hosts."""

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


# Real gio053 (DANDI 000053) inputs of the diagnostics' reproduction tests, on the lab hosts only.
PUBLIC = Path("/cumulus/edeno/lowocc/benchmark/public")
GIO053_SHANK = PUBLIC / "shank"
GIO053_CACHE = GIO053_SHANK / "session_r260" / "cache_thr60.npz"
real_gio053 = pytest.mark.skipif(
    not GIO053_CACHE.exists(), reason="the real gio053 session is on the lab hosts"
)


@pytest.fixture(scope="session")
def gio053_fold2() -> dict:
    """Held-out fold 2 of the whole-shank gio053 session on the grid of ``public/decode/decode_public.py``.

    That script's bins are ``pt[0] + k / 500`` for ``k`` up to ``floor((pt[-1] - pt[0]) * 500)``, held out
    by contiguous fifths; a spike's bin is the one whose ``[start, stop)`` holds it; the animal's position
    in a bin is the nearest tracking sample to its centre. Arrays of ``held_*`` are per held-out spike.
    """
    from non_local_detector import Environment

    from clusterless_high_d.comparison.data import track_graph_from_arrays

    cache = np.load(GIO053_CACHE)
    pt, xy, speed = cache["time"], cache["xy"], cache["speed"]
    n_bins = int(np.floor((pt[-1] - pt[0]) * 500 + 1e-9))
    edges = pt[0] + np.arange(n_bins + 1) / 500
    lo, hi = 2 * n_bins // 5, 3 * n_bins // 5
    held = edges[lo : hi + 1]
    centers = (held[:-1] + held[1:]) / 2
    t = cache["times_0"]
    inside = (t >= edges[0]) & (t < edges[-1])
    t = t[inside]
    channel = cache["channel_0"][inside]
    depth = cache["contact_locations_0"][:, 1][channel]
    marks = cache["marks_0"]
    is_held = (t >= held[0]) & (t < held[-1])
    rows = np.flatnonzero(inside)[is_held]
    held_marks = marks[rows]
    amplitude = np.zeros(len(t), np.float32)
    amplitude[is_held] = -held_marks[np.arange(len(rows)), channel[is_held]]
    del marks
    near = np.clip(np.searchsorted(pt, centers), 1, len(pt) - 1)
    near -= (centers - pt[near - 1]) < (pt[near] - centers)
    graph = track_graph_from_arrays(cache["node_positions"], cache["edges"])
    env = Environment(
        place_bin_size=3.0,
        track_graph=graph,
        edge_order=[tuple(map(int, e)) for e in cache["linear_edge_order"]],
        edge_spacing=0.0,
    ).fit_place_grid(position=xy)
    place_bin_centers = np.asarray(env.place_bin_centers_)[:, 0]
    animal = xy[near, 0]
    spike_bin = np.clip(np.searchsorted(held, t[is_held], "right") - 1, 0, len(centers) - 1)
    return {
        "position_time": pt,
        "position": xy[:, 0],
        "speed": speed,
        "window": (edges[0], edges[-1]),
        "held": held,
        "centers": centers,
        "time": t,
        "depth": depth,
        "is_held": is_held,
        "held_marks": held_marks,
        "held_amplitude": amplitude[is_held],
        "held_bin": spike_bin,
        "animal": animal,
        "running": speed[near] > 4,
        "place_bin_centers": place_bin_centers,
        "bin_position": np.abs(np.subtract.outer(animal, place_bin_centers)).argmin(1),
    }


@pytest.fixture(scope="session")
def gio053_l10_fold2(gio053_fold2) -> dict:
    """The stored fold-2 whole-shank fit with the 10 cm prior (``l10_f2_K640.pkl``, 640 Gaussians) and
    the mark intensity of every held-out spike in a running bin under it."""
    import pickle

    from clusterless_high_d.comparison.evidence_weight import spike_log_intensity

    with open(GIO053_SHANK / "l10_f2_K640.pkl", "rb") as handle:
        fit = pickle.load(handle)
    log_rate_maps = np.asarray(fit["log_rate_maps"], float).T  # stored (n_bins, K)
    running_spike = gio053_fold2["running"][gio053_fold2["held_bin"]]
    log_intensity, component = spike_log_intensity(
        fit["mixture"], log_rate_maps, gio053_fold2["held_marks"][running_spike]
    )
    return {
        "log_rate_maps": log_rate_maps,
        "running_spike": running_spike,
        "log_intensity": log_intensity,
        "component": component,
    }
