"""Simulate a one-shank loop session with known place fields and recorded waveforms.

usage: python scripts/simulate_loop_session.py CACHE.npz UNITS.npy OUT.npz [--shared-gain] [--seed 0]

UNITS.npy    sorted unit of every spike in the cache's times_0, -1 for none
--shared-gain  multiply every rate by the recording's own total-rate fluctuation

Writes a session cache with simulated times_0 and marks_0, plus the truth: ``cell``,
``source`` (recorded spike each waveform came from) and ``fields``.
"""

import argparse

import numpy as np

from clusterless_high_d.comparison.data import build_recording, decode_grid, on_grid
from clusterless_high_d.simulation import shared_gain, simulate_session

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("cache")
parser.add_argument("units")
parser.add_argument("out")
parser.add_argument("--shared-gain", action="store_true")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--bin-seconds", type=float, default=0.002)
args = parser.parse_args()

cache = np.load(args.cache)
if len(cache["sort_groups"]) != 1 or len(cache["edges"]) != 1:
    raise ValueError("expected one sort group and a track of one edge")
length = float(np.linalg.norm(np.diff(cache["node_positions"], axis=0)))
recording = build_recording(
    name="recorded",
    position_time=cache["time"],
    position=cache["xy"],
    speed=cache["speed"],
    spike_times=[cache["times_0"]],
    marks=[np.zeros((len(cache["times_0"]), 1))],
    bin_seconds=args.bin_seconds,
    environment={},
    position_interpolation="nearest",
)
position, (spike_times,) = recording.position[:, 0], recording.spike_times
inside = on_grid(cache["times_0"], decode_grid(cache["time"], args.bin_seconds), args.bin_seconds)
gain = None
if args.shared_gain:
    edges = np.append(recording.time, recording.time[-1] + args.bin_seconds) - args.bin_seconds / 2
    n_places = int(round(length))
    gain = shared_gain(
        np.histogram(spike_times, edges)[0],
        np.clip(position.astype(int), 0, n_places - 1),
        recording.speed > 4,
        n_places,
    )
session = simulate_session(
    np.random.default_rng(args.seed),
    recording.time,
    position,
    recording.speed,
    spike_times,
    np.load(args.units)[inside],
    length,
    gain=gain,
)
source = np.flatnonzero(inside)[session.source]
out = {key: cache[key] for key in cache.files}
out |= {"times_0": session.spike_times, "marks_0": cache["marks_0"][source], "source": source}
out |= {"cell": session.cell, "fields": session.fields, "units": session.units}
np.savez(args.out, **out)
print(f"{len(session.units)} cells, {len(source)} spikes, {session.n_dropped} dropped")
