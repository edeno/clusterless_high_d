"""Decode one fold of a simulated gio053 session from its planted truth, before any spike extraction.

usage: JAX_PLATFORMS=cpu python scripts/decode_sim_truth.py RUN_DIR FOLD OUT.json [--split-dataset NAME]

Two decodes of the held-out contiguous fifth FOLD (0-4) of the session in RUN_DIR, written by
``scripts/mearec_generate_session.py``; they read the NWB ``units`` table and position, nothing extracted:
  oracle  the Poisson likelihood of the units' spikes under the true fields in ``fields.npz`` (target rates;
          the generator drew spikes at a rate raised for its 2 ms refractory period, the oracle does not), at
          the sorted classifier's place bins, smoothed with that classifier's transitions and initial
          conditions as ``comparison.loop.score_loop_fold`` does.
  sorted  the decode that gave 5.4-5.5 cm on real gio053 (``public/decode/decode_public.py gio053 sorted_kde``,
          which is not imported: it needs a GPU and real paths): ``ContFragSortedSpikesClassifier`` with
          ``sorted_spikes_kde``, 2 ms bins, 3 cm place bins, units with 50+ spikes, encoding on running
          (> 4 cm/s) samples outside the held-out fifth and the tracking samples bracketing it, position gaps
          > 0.25 s passed as is_missing, package defaults otherwise.
Position, speed and the track graph are the real session's, which the simulation copied: position from the NWB
(checked equal to the real position file's samples), speed from that file (the NWB has none), the single-edge
track graph from the real ``cache_thr60.npz`` beside it (the simulation writes none).
Both are scored in held-out running bins (> 4 cm/s, not missing) by the shortest distance around the loop
(``comparison.loop.loop_distance``) and by decode_public's linear distance; chance is the decode against the
animal half the scored bins later.

``--split-dataset NAME`` takes the held-out bins from ``comparison.data.HeldOutSplit`` of the registry dataset NAME
at FOLD (the split ``scripts/decode_loop.py`` scores), in place of the contiguous fifth above: the decode grid is
that recording's (bin ``k`` centred at ``k * bin_seconds``, where the default grid's bin ``k`` starts there), the
animal's position and speed per bin are its, and the scored bins are its held-out running bins. The sorted decode
trains on running samples outside the held-out span and the tracking samples bracketing it, as without the option.
"""

import argparse
import hashlib
import json
import os
import socket
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import h5py  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import networkx as nx  # noqa: E402
import non_local_detector as nld  # noqa: E402
import numpy as np  # noqa: E402

from clusterless_high_d.comparison.data import HeldOutSplit, load_recording  # noqa: E402
from clusterless_high_d.comparison.loop import loop_distance, smooth  # noqa: E402
from clusterless_high_d.comparison.metrics import env_coordinates  # noqa: E402
from clusterless_high_d.comparison.provenance import run_provenance  # noqa: E402
from clusterless_high_d.mearec_sim.oracle import oracle_log_likelihood  # noqa: E402
from clusterless_high_d.mearec_sim.provenance import file_digest  # noqa: E402

FS, BIN_CM, RUN_CM_S, GAP_S, N_FOLDS, MIN_SPIKES = 500, 3.0, 4.0, 0.25, 5, 50
POSITION = "processing/behavior/Position/position"


def fingerprint(*arrays) -> str:
    """SHA-256 over shapes, dtypes and bytes of the arrays."""
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def read_session(run_dir: Path):
    """Units, position and the real session's speed and track graph for a simulated session."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    config = manifest["config"]
    nwb = next(run_dir.glob("*.nwb"))
    with h5py.File(nwb, "r") as f:
        ids = f["units/id"][:]
        stop = f["units/spike_times_index"][:].astype(int)
        flat = f["units/spike_times"][:]
        units = [flat[i:j] for i, j in zip(np.r_[0, stop[:-1]], stop, strict=False)]
        series = f[POSITION]
        time_s = series["timestamps"][:]
        x_cm = series["data"][:] * series["data"].attrs["conversion"] * 100.0  # metres -> cm
    fields = np.load(run_dir / "fields.npz")
    if not np.array_equal(ids, fields["unit_id"]):
        raise ValueError("units table and fields.npz list different units")

    real_position = Path(config["inputs"]["position"])
    real = np.load(real_position)
    first = np.flatnonzero(real["time"] >= config["window_s"][0])[0]
    window = slice(first, first + len(time_s))
    if not (
        np.allclose(time_s, real["time"][window] - config["window_s"][0], rtol=0, atol=1e-9)
        and np.array_equal(x_cm, real["xy"][window, 0])
    ):
        raise ValueError("NWB position is not the real position file's samples in the window")
    cache = real_position.parent / "cache_thr60.npz"
    graph = {k: np.load(cache)[k] for k in ("node_positions", "edges", "linear_edge_order")}
    inputs = {
        "manifest": file_digest(run_dir / "manifest.json"),
        "fields": file_digest(run_dir / "fields.npz"),
        "real_position": file_digest(real_position),
        "track_graph_cache": file_digest(cache),
        "nwb_path": str(nwb),
        "nwb_size_bytes": nwb.stat().st_size,
        "units_position_fingerprint": fingerprint(ids, flat, stop, time_s, x_cm),
    }
    return units, fields, time_s, x_cm, real["speed"][window], graph, inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("fold", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split-dataset")
    parser.add_argument("--registry", default="configs/comparison_datasets.yaml")
    args = parser.parse_args()
    assert jax.default_backend() == "cpu", jax.default_backend()

    units, fields, pt, x_cm, speed, graph_arrays, inputs = read_session(args.run_dir)
    xy = np.column_stack([x_cm, np.zeros_like(x_cm)])
    length = float(fields["length_cm"])
    gap = np.flatnonzero(np.diff(pt) > GAP_S)
    intervals = np.column_stack([np.r_[pt[0], pt[gap + 1]], np.r_[pt[gap], pt[-1]]])
    intervals = intervals[intervals[:, 1] > intervals[:, 0]]
    n_bins = int(np.floor((pt[-1] - pt[0]) * FS + 1e-9))
    edges = pt[0] + np.arange(n_bins + 1) / FS
    lo, hi = args.fold * n_bins // N_FOLDS, (args.fold + 1) * n_bins // N_FOLDS
    recording = None
    if args.split_dataset:
        recording = load_recording(args.split_dataset, args.registry)
        split = HeldOutSplit.from_recording(recording, args.fold, N_FOLDS)
        held_bins = np.flatnonzero(split.is_held)
        if not (
            len(split.runs) == 1
            and np.array_equal(held_bins, split.runs[0])
            and np.isclose(recording.bin_seconds * FS, 1.0)
            and np.isclose(recording.time[0], pt[0])
        ):
            raise ValueError(
                f"{args.split_dataset} fold {args.fold} is not one run on this session's 2 ms grid"
            )
        half = recording.bin_seconds / 2
        edges = np.r_[recording.time - half, recording.time[-1] + half]
        lo, hi = int(held_bins[0]), int(held_bins[-1]) + 1

    units = [np.sort(s[(s >= edges[0]) & (s < edges[-1])]) for s in units]
    keep = [i for i, s in enumerate(units) if len(s) >= MIN_SPIKES]
    spikes = [units[i] for i in keep]
    unit_fields = np.asarray(fields["fields"])[keep]

    nodes = graph_arrays["node_positions"]
    graph = nx.Graph()
    for k, p in enumerate(nodes):
        graph.add_node(k, pos=tuple(map(float, p)))
    for e, (u, v) in enumerate(graph_arrays["edges"]):
        graph.add_edge(
            int(u), int(v), distance=float(np.linalg.norm(nodes[u] - nodes[v])), edge_id=e
        )
    env = nld.Environment(
        place_bin_size=BIN_CM,
        track_graph=graph,
        edge_order=[tuple(map(int, e)) for e in graph_arrays["linear_edge_order"]],
        edge_spacing=0.0,
    )
    model = nld.ContFragSortedSpikesClassifier(
        environments=env, sorted_spikes_algorithm="sorted_spikes_kde"
    )

    first = max(
        int(np.searchsorted(pt, edges[lo])) - 1, 0
    )  # bracketing tracking samples stay out too
    last = int(np.searchsorted(pt, edges[hi]))
    train = np.isfinite(speed) & (speed > RUN_CM_S)
    train[first : last + 1] = False
    print(
        f"fold {args.fold}: {len(spikes)} of {len(units)} units, {sum(map(len, spikes))} spikes, "
        f"{train.mean():.1%} of samples train",
        flush=True,
    )
    start = time.perf_counter()
    model.fit(
        position_time=pt,
        position=xy,
        spike_times=spikes,
        is_training=train,
        valid_position_intervals=intervals,
    )
    fit_s = time.perf_counter() - start

    held = edges[lo : hi + 1]
    centers = (held[:-1] + held[1:]) / 2
    missing = np.zeros(hi - lo, bool)
    for g in gap:
        missing |= (held[1:] > pt[g]) & (held[:-1] < pt[g + 1])
    held_spikes = [s[(s >= held[0]) & (s < held[-1])] for s in spikes]

    start = time.perf_counter()
    result = model.predict(spike_times=held_spikes, time_edges=held, is_missing=missing)
    predict_s = time.perf_counter() - start
    index = result.acausal_posterior.indexes["state_bins"]
    states = np.asarray(index.get_level_values("state")).astype(str)
    names = list(dict.fromkeys(states))
    position_level = [n for n in index.names if n != "state"]
    bins = np.column_stack([np.asarray(index.get_level_values(n), float) for n in position_level])
    posterior = np.asarray(result.acausal_posterior.values, np.float32)
    summed = sum(np.nan_to_num(posterior[:, states == n]) for n in names)
    assert np.allclose(summed.sum(1), 1, atol=1e-3), (summed.sum(1).min(), summed.sum(1).max())
    sorted_decoded = bins[states == names[0]][summed.argmax(1)][:, 0]

    start = time.perf_counter()
    env_fit = model.environments_[0]
    place = np.asarray(env_fit.place_bin_centers_)[:, 0]
    state_ind = np.asarray(model.state_ind_)
    transition = jnp.asarray(
        np.asarray(model.continuous_state_transitions_)
        * np.asarray(model.discrete_state_transitions_)[np.ix_(state_ind, state_ind)],
        jnp.float32,
    )
    initial = jnp.asarray(np.asarray(model.initial_conditions_), jnp.float32)
    n_states = state_ind.size // place.size
    log_likelihood = oracle_log_likelihood(unit_fields, held_spikes, held, place)
    log_likelihood[missing] = 0.0
    smoothed = np.asarray(
        smooth(jnp.asarray(np.tile(log_likelihood, n_states), jnp.float32), transition, initial)
    )
    oracle_decoded = place[smoothed.reshape(len(centers), n_states, -1).sum(axis=1).argmax(axis=1)]
    oracle_s = time.perf_counter() - start

    if recording is None:
        nearest = np.clip(
            np.searchsorted(pt, centers), 1, len(pt) - 1
        )  # nearest sample, not interpolated
        nearest -= (centers - pt[nearest - 1]) < (pt[nearest] - centers)
        animal = np.asarray(env_fit.decoding_position(xy[nearest])).reshape(len(centers), -1)[:, 0]
        bin_speed = speed[nearest]
    else:  # the recording's own nearest-sample position and speed, as decode_loop scores them
        animal = env_coordinates(env_fit, recording.position[lo:hi])[:, 0]
        bin_speed = recording.speed[lo:hi]
    scored = ~missing & (bin_speed > RUN_CM_S)
    later = np.roll(animal[scored], scored.sum() // 2)

    def summarize(decoded, truth):
        out = {}
        for label, error in (
            ("loop", loop_distance(decoded[scored], truth, length)),
            ("linear", np.abs(decoded[scored] - truth)),
        ):
            out[label] = {
                "median_cm": float(np.median(error)),
                "p75_cm": float(np.percentile(error, 75)),
                "within_20cm": float(np.mean(error < 20)),
            }
        return out

    row = {
        "run_dir": str(args.run_dir),
        "fold": args.fold,
        "split_dataset": args.split_dataset,
        "split_data_fingerprint": None if recording is None else recording.fingerprint(),
        "host": socket.gethostname(),
        "n_units": len(spikes),
        "n_units_in_table": len(units),
        "n_spikes": int(sum(map(len, spikes))),
        "n_place_bins": int(place.size),
        "n_scored_bins": int(scored.sum()),
        "heldout_seconds": float((hi - lo) / FS),
        "missing_seconds": float(missing.sum() / FS),
        "loop_length_cm": length,
        "oracle": summarize(oracle_decoded, animal[scored]),
        "sorted": summarize(sorted_decoded, animal[scored]),
        "chance": {
            "sorted": summarize(sorted_decoded, later),
            "oracle": summarize(oracle_decoded, later),
        },
        "fit_s": fit_s,
        "predict_s": predict_s,
        "oracle_s": oracle_s,
        "inputs": inputs,
        "decode_fingerprint": fingerprint(
            held, sorted_decoded, oracle_decoded, animal, scored, np.asarray(unit_fields)
        ),
        "provenance": run_provenance(seeds={}),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(row, indent=1, default=str))
    np.savez_compressed(
        args.out.with_suffix(".npz"),
        time=centers,
        animal=animal,
        scored=scored,
        sorted_decoded=sorted_decoded,
        oracle_decoded=oracle_decoded,
    )
    print(json.dumps({k: row[k] for k in ("fold", "oracle", "sorted", "chance")}), flush=True)


if __name__ == "__main__":
    main()
