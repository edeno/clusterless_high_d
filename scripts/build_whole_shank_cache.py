"""Build the whole-shank cache of a session: every contact of the probe as one electrode.

usage: python scripts/build_whole_shank_cache.py SESSION_DATA_DIR OUT_DIR [--radius-um 260] [--threshold 60]

SESSION_DATA_DIR is an extraction output folder (``preproc/sg*.npy``, ``work/sg*_det.npz`` and
``cache_thr60.npz``, the block cache). Writes ``OUT_DIR/cache_thr60.npz`` and ``OUT_DIR/noise/noise60.npz``,
the files the ``clusterless_cache_npz`` loader reads, with the rules of the whole-shank cache of real gio053:

* Spikes are negative peaks below ``-threshold`` uV that are the smallest within 100 um and 3 samples
  (``waveforms.detection.detect_spikes``), found across every contact of the blocks together. Every local
  peak is its own spike: simultaneous spikes of distant cells are all kept.
* A mark is the voltage on every contact at the peak sample. Contacts further than ``--radius-um`` from the
  spike's peak contact are zero: another spike is usually under way there.
* Spikes outside the block cache's time window are dropped, and so are those at the samples the block
  extraction dropped as probe-wide events (its detections that are not in its cache).
* Noise is the covariance of one sample across contacts, from samples where a contact has no spike within
  100 um and 60 samples, with the correlation eigenvalues raised to 0.02.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from clusterless_high_d.waveforms.detection import (
    detect_spikes,
    extract_clips,
    mask_distant_contacts,
)
from clusterless_high_d.waveforms.noise import (
    raise_correlation_eigenvalues,
    space_time_noise_covariance,
)

DETECTION_RADIUS_UM = 100.0
SWEEP = 3
CHUNK = 60_000
NOISE_WINDOW = 30_000
NOISE_WINDOWS = 90
NOISE_FLOOR = 0.02
COPIED = (
    "time",
    "xy",
    "speed",
    "node_positions",
    "edges",
    "linear_edge_order",
    "linear_edge_spacing",
)


@dataclass
class Session:
    """The blocks of an extraction output folder, read as one probe.

    Attributes
    ----------
    root : Path
    block_cache : NpzFile
        The block cache ``cache_thr60.npz``: position, and the spikes each block kept.
    voltage : list of ndarray
        Memory-mapped ``preproc/sg*.npy``, each (n_samples, n_block_contacts_in_file).
    columns : list of NDArray[np.intp]
        For each block, the columns of its file that the block extraction kept.
    order : NDArray[np.intp], shape (n_contacts,)
        Sort of the kept columns, concatenated over blocks, by depth then by x.
    locations : NDArray[np.float64], shape (n_contacts, 2)
        Contact coordinates, um, in that order.
    fs, time_offset_s : float
    first_sample : int
        Sample of the preprocessed file that is index 0 of the stored voltage.
    n_samples : int
    """

    root: Path
    block_cache: np.lib.npyio.NpzFile
    voltage: list
    columns: list
    order: NDArray[np.intp]
    locations: NDArray[np.float64]
    fs: float
    time_offset_s: float
    first_sample: int
    n_samples: int

    def read_traces(self, start: int, stop: int) -> NDArray[np.float32]:
        """Voltage of samples ``start..stop-1``, shape (stop - start, n_contacts)."""
        blocks = [
            np.asarray(v[start:stop])[:, k] for v, k in zip(self.voltage, self.columns, strict=True)
        ]
        return np.concatenate(blocks, axis=1)[:, self.order]

    def sample_time(self, sample: int | NDArray) -> float | NDArray:
        """Session time, s, of a sample index."""
        return (self.first_sample + sample) / self.fs - self.time_offset_s


@dataclass
class WholeShankSpikes:
    """Spikes of a stretch of the session on the whole shank.

    Attributes
    ----------
    detected_sample, detected_channel : NDArray[np.intp], each shape (n_detected,)
        Every peak found, before the window and probe-wide filters.
    time : NDArray[np.float64], shape (n_spikes,)
    channel : NDArray[np.intp], shape (n_spikes,)
        Peak contact, index into ``Session.locations``.
    marks : NDArray[np.float32], shape (n_spikes, n_contacts)
    n_dropped_probe_wide : int
        Spikes inside the window at samples the block extraction dropped.
    """

    detected_sample: NDArray[np.intp]
    detected_channel: NDArray[np.intp]
    time: NDArray[np.float64]
    channel: NDArray[np.intp]
    marks: NDArray[np.float32]
    n_dropped_probe_wide: int


def open_session(root: str | Path) -> Session:
    """Open an extraction output folder (see the module docstring)."""
    root = Path(root)
    block_cache = np.load(root / "cache_thr60.npz")
    groups = [int(g) for g in block_cache["sort_groups"]]
    meta = [json.loads((root / "preproc" / f"sg{g}.npy.json").read_text()) for g in groups]
    voltage = [np.load(root / "preproc" / f"sg{g}.npy", mmap_mode="r") for g in groups]
    for key in ("fs", "first_sample", "time_offset_s", "n_samples"):
        if len({m[key] for m in meta}) != 1:
            raise ValueError(f"the blocks disagree on {key}")
    columns, locations = [], []
    for i, m in enumerate(meta):
        kept = np.asarray(block_cache[f"contact_locations_{i}"], float)
        stored = np.asarray(m["channel_locations"], float)
        columns.append(
            np.array([int(np.flatnonzero(np.abs(stored - xy).sum(1) < 1e-6)[0]) for xy in kept])
        )
        locations.append(kept)
    locations = np.concatenate(locations)
    order = np.lexsort((locations[:, 0], locations[:, 1]))
    return Session(
        root=root,
        block_cache=block_cache,
        voltage=voltage,
        columns=columns,
        order=order,
        locations=locations[order],
        fs=float(meta[0]["fs"]),
        time_offset_s=float(meta[0]["time_offset_s"]),
        first_sample=int(meta[0]["first_sample"]),
        n_samples=int(meta[0]["n_samples"]),
    )


def probe_wide_samples(session: Session) -> NDArray[np.int64]:
    """Samples of detections that a block's extraction dropped, over all blocks, sorted and unique.

    A block's detection (``work/sg*_det.npz``) holds every peak of its contacts; its cache holds those it
    kept. The difference is what the coincidence filter dropped, plus peaks outside the window.
    """
    dropped = []
    for i, group in enumerate(session.block_cache["sort_groups"]):
        detected = np.load(session.root / "work" / f"sg{int(group)}_det.npz")["sample"]
        kept_time = session.block_cache[f"times_{i}"]
        kept = np.round((kept_time + session.time_offset_s) * session.fs - session.first_sample)
        dropped.append(np.setdiff1d(detected, kept.astype(np.int64)))
    return np.unique(np.concatenate(dropped))


def whole_shank_spikes(
    session: Session,
    threshold: float = 60.0,
    radius_um: float = 260.0,
    start: int = 0,
    stop: int | None = None,
) -> WholeShankSpikes:
    """Spikes of samples ``start..stop-1`` on the whole shank, as the module docstring describes.

    The voltage on either side of the stretch is read, so a stretch gives the spikes the whole recording
    has there.
    """
    stop = session.n_samples if stop is None else stop
    low, high = max(start - SWEEP, 0), min(stop + SWEEP, session.n_samples)
    sample, channel = detect_spikes(
        lambda a, b: session.read_traces(low + a, low + b),
        high - low,
        session.locations,
        threshold,
        DETECTION_RADIUS_UM,
        SWEEP,
        CHUNK,
    )
    sample += low
    inside = (sample >= start) & (sample < stop)
    sample, channel = sample[inside], channel[inside]

    time = session.sample_time(sample)
    tracked = session.block_cache["time"]
    in_window = (time >= tracked[0]) & (time <= tracked[-1])
    dropped = np.isin(sample, probe_wide_samples(session)) & in_window
    keep = in_window & ~dropped
    kept_sample, kept_channel = sample[keep], channel[keep]

    marks = np.empty((kept_sample.size, len(session.locations)), np.float32)
    bounds = np.searchsorted(kept_sample, np.arange(start - start % CHUNK, stop + CHUNK, CHUNK))
    for first, last in zip(bounds[:-1], bounds[1:], strict=True):
        if (
            last > first
        ):  # one stretch of spikes at a time: extract_clips reads from its first spike to its last
            rows = slice(first, last)
            clips = extract_clips(session.read_traces, kept_sample[rows], clip_length=1, centre=0)
            marks[rows] = mask_distant_contacts(
                clips[:, 0], kept_channel[rows], session.locations, radius_um
            )
    return WholeShankSpikes(
        detected_sample=sample,
        detected_channel=channel,
        time=time[keep],
        channel=kept_channel,
        marks=marks,
        n_dropped_probe_wide=int(dropped.sum()),
    )


def whole_shank_noise(session: Session, spikes: WholeShankSpikes) -> NDArray[np.float64]:
    """Noise covariance across contacts, shape (n_contacts, n_contacts), of a whole-recording detection.

    The windows are drawn as the whole-shank noise of real gio053 drew them, from all but the last
    ``NOISE_WINDOW`` samples.
    """
    covariance = space_time_noise_covariance(
        session.read_traces,
        session.n_samples - NOISE_WINDOW,
        session.locations,
        spikes.detected_sample,
        spikes.detected_channel,
        np.random.default_rng(0),
        clip_length=1,
        radius_um=DETECTION_RADIUS_UM,
        guard=60,
        n_windows=NOISE_WINDOWS,
        window=NOISE_WINDOW,
    )
    return raise_correlation_eigenvalues(covariance, NOISE_FLOOR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--radius-um", type=float, default=260.0)
    parser.add_argument("--threshold", type=float, default=60.0)
    args = parser.parse_args()

    session = open_session(args.session_dir)
    spikes = whole_shank_spikes(session, args.threshold, args.radius_um)
    print(
        f"{len(session.locations)} contacts; detected {spikes.detected_sample.size}, dropped as probe-wide "
        f"{spikes.n_dropped_probe_wide}, kept {spikes.time.size}",
        flush=True,
    )
    noise = whole_shank_noise(session, spikes)
    (args.out_dir / "noise").mkdir(parents=True, exist_ok=True)
    np.savez(args.out_dir / "noise" / "noise60.npz", noise_cov_0=noise, sort_groups=np.array([1]))
    cache = session.block_cache
    np.savez(
        args.out_dir / "cache_thr60.npz",
        **{key: cache[key] for key in (*COPIED, "recording_gaps") if key in cache.files},
        sort_groups=np.array([1]),
        times_0=spikes.time,
        marks_0=spikes.marks,
        contact_locations_0=session.locations,
        channel_0=spikes.channel,
    )
    print("wrote", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
