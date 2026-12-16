"""Recordings and held-out splits for likelihood comparisons.

A :class:`ClusterlessRecording` holds one session's clusterless spikes, marks and
position on a regular decode grid, with everything a candidate may need from the
recording (environment, contact positions, measured noise). Recordings are
loaded by name from a YAML registry (``configs/comparison_datasets.yaml``); each
entry names a loader registered here with :func:`register_loader`, so a new
dataset in an existing format needs only a YAML entry, and a new format needs one
loader function.

A :class:`HeldOutSplit` is one cross-validation fold of a recording: which decode
bins are held out, their contiguous runs, and which spikes are training spikes.

Grid rule (from the RS58 harness): bins are centred on
``np.arange(position_time[0], position_time[-1], bin_seconds)``; position and
speed are linearly interpolated to the bin centres; spikes before the first
centre or at or after the last centre plus half a bin are dropped.
On a track whose ends join (a virtual-reality loop), tracked position jumps from one
end to the other and interpolation would invent positions in between: such recordings
use ``position_interpolation="nearest"``, the nearest tracked sample.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray

from clusterless_high_d.comparison.noise import nearest_index
from clusterless_high_d.cv import contiguous_runs, fold_labels

DEFAULT_REGISTRY = Path(__file__).resolve().parents[3] / "configs" / "comparison_datasets.yaml"

Loader = Callable[..., "ClusterlessRecording"]
LOADERS: dict[str, Loader] = {}


def register_loader(name: str) -> Callable[[Loader], Loader]:
    """Register a function that builds a :class:`ClusterlessRecording` from a registry entry.

    The function receives the entry's keys (other than ``loader``) as keyword
    arguments, plus ``name``.
    """

    def decorator(function: Loader) -> Loader:
        LOADERS[name] = function
        return function

    return decorator


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes, as hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ClusterlessRecording:
    """Clusterless spikes, marks and position of one session on a regular decode grid.

    Attributes
    ----------
    name : str
        Registry name of the dataset.
    time : NDArray, shape (n_time,)
        Decode-bin centres in seconds, spaced ``bin_seconds`` apart.
    position : NDArray, shape (n_time, n_position_dims)
        Animal position at the bin centres.
    speed : NDArray, shape (n_time,)
        Animal speed at the bin centres, cm/s.
    spike_times : list of NDArray, each shape (n_spikes_e,)
        Spike times per electrode, seconds, sorted.
    marks : list of NDArray, each shape (n_spikes_e, n_features_e)
        Waveform features per electrode, float64.
    bin_seconds : float
        Decode-bin width.
    environment : dict
        Keyword arguments of ``non_local_detector.Environment`` (place bin size,
        and track graph, edge order and spacing for a linearized track).
    contact_positions : list of NDArray or None
        Per electrode, shape (n_features_e, 2): contact coordinates in the same
        order as the mark columns. None when the recording has no geometry.
    noise_covariances : list of NDArray or None
        Per electrode, shape (n_features_e, n_features_e): measured channel noise
        covariance of the mark units. None when not measured.
    sources : dict
        Input files and their SHA-256, ``{path: sha256}``.
    description : str
        Free text from the registry.
    feature_split : tuple or None
        ``(fold, n_folds, scheme)`` whose training spikes the marks were fitted on,
        for marks such as PCA scores. None for marks with nothing fitted.
    electrode_ids : list of int or None
        Identity of every electrode (the sort group), which matches electrodes between
        recordings of one session made at different thresholds.
    is_observed : NDArray[np.bool_] or None, shape (n_time,)
        False in bins that overlap a gap (no recording, removed artifacts, or lost
        tracking). Such bins neither train nor are held out. None when there are none.
    """

    name: str
    time: NDArray[np.float64]
    position: NDArray[np.float64]
    speed: NDArray[np.float64]
    spike_times: list[NDArray[np.float64]]
    marks: list[NDArray[np.float64]]
    bin_seconds: float
    environment: dict[str, Any]
    contact_positions: list[NDArray[np.float64]] | None = None
    noise_covariances: list[NDArray[np.float64]] | None = None
    sources: dict[str, str] = field(default_factory=dict)
    description: str = ""
    feature_split: tuple[int, int, str] | None = None
    electrode_ids: list[int] | None = None
    is_observed: NDArray[np.bool_] | None = None

    @property
    def n_electrodes(self) -> int:
        """Number of electrodes (spike streams)."""
        return len(self.spike_times)

    @property
    def sampling_frequency(self) -> float:
        """Decode-bin rate in Hz."""
        return 1.0 / self.bin_seconds

    def make_environment(self) -> Any:
        """A fresh, unfitted ``non_local_detector.Environment`` for this recording."""
        from non_local_detector import Environment

        return Environment(**self.environment)

    def fingerprint(self) -> str:
        """SHA-256 over the grid, position and every spike time and mark.

        Identifies the exact data a score was computed on, whatever files or
        loaders produced it.
        """
        digest = hashlib.sha256()
        observed = [] if self.is_observed is None else [self.is_observed]
        arrays = (self.time, self.position, self.speed, *self.spike_times, *self.marks, *observed)
        for array in arrays:
            array = np.ascontiguousarray(array)
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(array.tobytes())
        digest.update(json.dumps(_jsonable_environment(self.environment), sort_keys=True).encode())
        return digest.hexdigest()


def _jsonable_environment(environment: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in environment.items():
        if key == "track_graph" and value is not None:
            out[key] = {
                "nodes": [[int(n), list(map(float, d["pos"]))] for n, d in value.nodes(data=True)],
                "edges": sorted([int(u), int(v)] for u, v in value.edges()),
            }
        else:
            out[key] = value
    return out


def decode_grid(position_time: ArrayLike, bin_seconds: float) -> NDArray[np.float64]:
    """Decode-bin centres of a session (see module docstring)."""
    return np.arange(position_time[0], position_time[-1], bin_seconds)


def on_grid(spike_times: NDArray, time: NDArray, bin_seconds: float) -> NDArray[np.bool_]:
    """Which spikes fall inside the decode grid."""
    return (spike_times >= time[0]) & (spike_times < time[-1] + bin_seconds / 2)


def overlaps_interval(time: NDArray, bin_seconds: float, intervals: ArrayLike) -> NDArray[np.bool_]:
    """Whether each bin centred at ``time`` overlaps any ``(start, stop)`` interval."""
    half = bin_seconds / 2
    out = np.zeros(time.size, bool)
    for start, stop in np.reshape(np.asarray(intervals, np.float64), (-1, 2)):
        first = np.searchsorted(time, start - half, side="right")
        out[first : np.searchsorted(time, stop + half, side="left")] = True
    return out


def build_recording(
    *,
    name: str,
    position_time: ArrayLike,
    position: ArrayLike,
    speed: ArrayLike,
    spike_times: Sequence[ArrayLike],
    marks: Sequence[ArrayLike],
    bin_seconds: float,
    environment: dict[str, Any],
    contact_positions: Sequence[ArrayLike] | None = None,
    noise_covariances: Sequence[ArrayLike] | None = None,
    sources: dict[str, str] | None = None,
    description: str = "",
    position_interpolation: str = "linear",
    feature_split: tuple[int, int, str] | None = None,
    electrode_ids: Sequence[int] | None = None,
    gaps: ArrayLike | None = None,
    max_tracking_gap: float | None = None,
) -> ClusterlessRecording:
    """Put tracked position and spikes on the regular decode grid (see module docstring).

    Parameters
    ----------
    name : str
    position_time : array_like, shape (n_position,)
        Tracking timestamps, seconds, increasing.
    position : array_like, shape (n_position,) or (n_position, n_position_dims)
    speed : array_like, shape (n_position,)
    spike_times : sequence of array_like, each shape (n_spikes_e,)
    marks : sequence of array_like, each shape (n_spikes_e, n_features_e)
    bin_seconds : float
    environment : dict
        ``Environment`` keyword arguments.
    contact_positions, noise_covariances : sequence of array_like, optional
        Per electrode; checked against the mark dimension.
    sources : dict, optional
    description : str, optional
    position_interpolation : {"linear", "nearest"}, optional
        How tracked position and speed are put on the grid.
    feature_split, electrode_ids : optional
        See :class:`ClusterlessRecording`.
    gaps : array_like, shape (n_gaps, 2), optional
        Start and stop, in seconds, of time when spikes could not be recorded.
    max_tracking_gap : float, optional
        Tracking samples further apart than this, in seconds, are a gap too. By default
        position is interpolated however long tracking was lost.

    Returns
    -------
    ClusterlessRecording
    """
    position_time = np.asarray(position_time, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    if position.ndim == 1:
        position = position[:, None]
    speed = np.asarray(speed, dtype=np.float64)
    time = decode_grid(position_time, bin_seconds)
    if position_interpolation == "linear":
        grid_position = np.column_stack(
            [np.interp(time, position_time, position[:, d]) for d in range(position.shape[1])]
        )
        grid_speed = np.interp(time, position_time, speed)
    elif position_interpolation == "nearest":
        nearest = nearest_index(position_time, time)
        grid_position, grid_speed = position[nearest], speed[nearest]
    else:
        raise ValueError(f"position_interpolation {position_interpolation!r} not linear/nearest")
    kept_times, kept_marks = [], []
    for electrode_times, electrode_marks in zip(spike_times, marks, strict=True):
        electrode_times = np.asarray(electrode_times, dtype=np.float64)
        electrode_marks = np.asarray(electrode_marks, dtype=np.float64)
        keep = on_grid(electrode_times, time, bin_seconds)
        kept_times.append(electrode_times[keep])
        kept_marks.append(electrode_marks[keep])
    unobserved = np.reshape(np.asarray([] if gaps is None else gaps, np.float64), (-1, 2))
    if max_tracking_gap is not None:
        lost = np.flatnonzero(np.diff(position_time) > max_tracking_gap)
        tracking = np.column_stack([position_time[lost], position_time[lost + 1]])
        unobserved = np.concatenate([unobserved, tracking])
    is_observed = ~overlaps_interval(time, bin_seconds, unobserved)
    n_features = [m.shape[1] for m in kept_marks]
    if contact_positions is not None:
        contact_positions = [np.asarray(c, dtype=np.float64) for c in contact_positions]
        shapes = [c.shape[0] for c in contact_positions]
        if shapes != n_features:
            raise ValueError(f"contacts per electrode {shapes} != mark columns {n_features}")
    if noise_covariances is not None:
        noise_covariances = [np.asarray(c, dtype=np.float64) for c in noise_covariances]
        shapes = [c.shape for c in noise_covariances]
        if shapes != [(f, f) for f in n_features]:
            raise ValueError(f"noise covariance shapes {shapes} != mark columns {n_features}")
    return ClusterlessRecording(
        name=name,
        time=time,
        position=grid_position,
        speed=grid_speed,
        spike_times=kept_times,
        marks=kept_marks,
        bin_seconds=float(bin_seconds),
        environment=environment,
        contact_positions=contact_positions,
        noise_covariances=noise_covariances,
        sources=dict(sources or {}),
        description=description,
        feature_split=feature_split,
        electrode_ids=None if electrode_ids is None else [int(e) for e in electrode_ids],
        is_observed=None if is_observed.all() else is_observed,
    )


def read_registry(path: str | Path = DEFAULT_REGISTRY) -> dict[str, dict[str, Any]]:
    """Dataset registry entries, ``{name: entry}``."""
    with open(path) as handle:
        return yaml.safe_load(handle)


def load_recording(
    name: str, registry: str | Path = DEFAULT_REGISTRY, fold: int | None = None, **overrides: Any
) -> ClusterlessRecording:
    """Load a registered dataset by name.

    Parameters
    ----------
    name : str
        A key of the registry.
    registry : path, optional
        Registry YAML, by default ``configs/comparison_datasets.yaml``.
    fold : int, optional
        Fold to load, for datasets whose features have one file per fold.
    **overrides
        Loader arguments that replace or add to the entry's, e.g. ``features``.

    Returns
    -------
    ClusterlessRecording
    """
    entries = read_registry(registry)
    if name not in entries:
        raise KeyError(f"dataset {name!r} is not in {registry}; known: {sorted(entries)}")
    entry = {**entries[name], **overrides}
    loader = entry.pop("loader")
    if loader not in LOADERS:
        raise KeyError(f"dataset {name!r} names loader {loader!r}; known: {sorted(LOADERS)}")
    if "{fold}" in entry.get("features", ""):
        entry["fold"] = fold
    return LOADERS[loader](name=name, **entry)


def track_graph_from_arrays(node_positions: ArrayLike, edges: ArrayLike) -> Any:
    """A ``networkx`` track graph with ``pos``, ``distance`` and ``edge_id`` attributes."""
    import networkx as nx

    node_positions = np.asarray(node_positions, dtype=np.float64)
    graph = nx.Graph()
    for node, xy in enumerate(node_positions):
        graph.add_node(node, pos=tuple(xy))
    for edge_id, (u, v) in enumerate(np.asarray(edges)):
        distance = float(np.linalg.norm(node_positions[u] - node_positions[v]))
        graph.add_edge(int(u), int(v), distance=distance, edge_id=edge_id)
    return graph


@register_loader("clusterless_cache_npz")
def load_clusterless_cache_npz(
    *,
    name: str,
    cache: str,
    bin_seconds: float,
    place_bin_size: float,
    geometry: str | None = None,
    noise: str | None = None,
    description: str = "",
    position_interpolation: str = "linear",
    features: str | None = None,
    n_features: int | None = None,
    feature_folds: tuple[int, str] | None = None,
    fold: int | None = None,
    sort_groups: Sequence[int] | None = None,
    linearize: bool = True,
    artifacts: str | None = None,
    max_tracking_gap: float | None = None,
) -> ClusterlessRecording:
    """Load a cached clusterless session (the format of ``rs58_cache.py``).

    The cache is an ``.npz`` with ``time`` (n_position,), ``xy``
    (n_position, 2), ``speed`` (n_position,), ``sort_groups`` (n_electrodes,),
    ``times_<i>`` and ``marks_<i>`` per electrode ``i``, and, for a linearized
    track, ``node_positions``, ``edges``, ``linear_edge_order`` and
    ``linear_edge_spacing``. Time in ``recording_gaps`` (n_gaps, 2), when the cache
    has it, is left out of training and scoring.

    Parameters
    ----------
    name : str
    cache : str
        Path of the ``.npz``.
    bin_seconds : float
        Decode-bin width.
    place_bin_size : float
        Environment place-bin size, cm.
    geometry : str, optional
        JSON ``{str(sort_group): {"recording_locations": [[x, y], ...]}}`` with
        contacts in mark-column order. Without it, the cache's own
        ``contact_locations_<i>`` are used when it has them.
    noise : str, optional
        ``.npz`` with ``sort_groups`` and ``noise_cov_<i>`` per electrode, in the
        cache's electrode order (checked).
    description : str, optional
    position_interpolation : {"linear", "nearest"}, optional
        See :func:`build_recording`.
    features : str, optional
        ``.npz`` of fitted features that replace the marks, one file per fold when the
        path holds ``{fold}`` (written by
        ``scripts/build_pca_features.py``): ``extra_<i>`` (n_spikes_i, n_features) in
        the cache's spike order, ``noise_<i>``, ``fold``, ``n_folds`` and ``scheme``.
        Features have no contact positions, and their noise replaces ``noise``.
    n_features : int, optional
        Keep only the first columns of ``features``.
    feature_folds : (n_folds, scheme), optional
        The folds of one-file-per-fold ``features`` that do not record them.
    fold : int, optional
        Fold whose ``features`` file to load.
    sort_groups : sequence of int, optional
        Electrodes to keep, by default all.
    linearize : bool, optional
        Use the cache's track graph; False decodes position in two dimensions.
    artifacts : str, optional
        ``.npz`` whose ``artifact_intervals_all`` (n, 2) is time when some electrode's
        signal was removed as artifact. It is left out for every electrode.
    max_tracking_gap : float, optional
        See :func:`build_recording`.
    """
    data = np.load(cache)
    stored_groups = [int(s) for s in data["sort_groups"]]
    sort_groups = stored_groups if sort_groups is None else [int(s) for s in sort_groups]
    if missing := sorted(set(sort_groups) - set(stored_groups)):
        raise ValueError(f"{cache} has no sort groups {missing}")
    streams = [stored_groups.index(s) for s in sort_groups]
    sources = {str(cache): file_sha256(cache)}
    environment: dict[str, Any] = {"place_bin_size": float(place_bin_size)}
    if linearize and "node_positions" in data.files:
        environment.update(
            track_graph=track_graph_from_arrays(data["node_positions"], data["edges"]),
            edge_order=[tuple(int(x) for x in e) for e in data["linear_edge_order"]],
            edge_spacing=np.asarray(data["linear_edge_spacing"]).tolist(),
        )
    contact_positions = None
    if geometry is not None:
        with open(geometry) as handle:
            layout = json.load(handle)
        contact_positions = [layout[str(sg)]["recording_locations"] for sg in sort_groups]
        sources[str(geometry)] = file_sha256(geometry)
    elif "contact_locations_0" in data.files:
        contact_positions = [data[f"contact_locations_{i}"] for i in streams]
    gaps = [np.reshape(data["recording_gaps"], (-1, 2))] if "recording_gaps" in data.files else []
    if artifacts is not None:
        gaps.append(np.reshape(np.load(artifacts)["artifact_intervals_all"], (-1, 2)))
        sources[str(artifacts)] = file_sha256(artifacts)
    marks = [data[f"marks_{i}"] for i in streams]
    noise_covariances, feature_split = None, None
    if features is not None:
        per_fold = "{fold}" in features
        if per_fold and fold is None:
            raise ValueError(f"{name}: say which fold's features to load")
        features = features.format(fold=fold)
        fitted = np.load(features)
        marks = [fitted[f"extra_{i}"][:, :n_features] for i in streams]
        noise_covariances = [fitted[f"noise_{i}"][:n_features, :n_features] for i in streams]
        if "fold" in fitted.files:
            feature_split = (int(fitted["fold"]), int(fitted["n_folds"]), str(fitted["scheme"]))
        elif per_fold and feature_folds is not None:
            feature_split = (fold, int(feature_folds[0]), str(feature_folds[1]))
        else:
            raise ValueError(f"{features} does not say which training spikes it was fitted on")
        contact_positions = None
        sources[str(features)] = file_sha256(features)
        for i, rows in zip(streams, marks, strict=True):
            if len(rows) != len(data[f"times_{i}"]):
                raise ValueError(f"electrode {i}: {len(rows)} feature rows != spikes in the cache")
    elif noise is not None:
        measured = np.load(noise)
        if [int(s) for s in measured["sort_groups"]] != stored_groups:
            raise ValueError(
                f"noise file sort groups {measured['sort_groups'].tolist()} != cache {stored_groups}"
            )
        noise_covariances = [measured[f"noise_cov_{i}"] for i in streams]
        sources[str(noise)] = file_sha256(noise)
    return build_recording(
        name=name,
        position_time=data["time"],
        position=data["xy"],
        speed=data["speed"],
        spike_times=[data[f"times_{i}"] for i in streams],
        marks=marks,
        bin_seconds=bin_seconds,
        environment=environment,
        contact_positions=contact_positions,
        noise_covariances=noise_covariances,
        sources=sources,
        description=description,
        position_interpolation=position_interpolation,
        feature_split=feature_split,
        electrode_ids=sort_groups,
        gaps=np.concatenate(gaps) if gaps else None,
        max_tracking_gap=max_tracking_gap,
    )


@register_loader("state_space_playground")
def load_state_space_playground_session(
    *,
    name: str,
    nwb_file_name: str,
    epoch_name: str,
    bin_seconds: float,
    place_bin_size: float,
    area: str = "HPC",
    description: str = "",
) -> ClusterlessRecording:
    """Load a clusterless session through ``state_space_playground.session.load_session``.

    Needs the ``state_space_playground`` package (its own environment on the
    hosts). Head position and speed are used; the track graph is linearized.

    Parameters
    ----------
    name : str
    nwb_file_name : str
    epoch_name : str
    bin_seconds : float
    place_bin_size : float
    area : str, optional
        Key of the spike dictionaries, by default ``"HPC"``.
    description : str, optional
    """
    from state_space_playground.session import load_session

    session = load_session(nwb_file_name=nwb_file_name, epoch_name=epoch_name, use_sorted_hpc=False)
    info = session["position_info"]
    position_time = info.index.to_numpy()
    in_epoch = [
        (s >= position_time[0]) & (s <= position_time[-1]) for s in session["spike_times"][area]
    ]
    return build_recording(
        name=name,
        position_time=position_time,
        position=info[["head_position_x", "head_position_y"]].to_numpy(),
        speed=info["head_speed"].to_numpy(),
        spike_times=[s[k] for s, k in zip(session["spike_times"][area], in_epoch, strict=True)],
        marks=[
            np.asarray(f)[k]
            for f, k in zip(session["spike_waveform_features"][area], in_epoch, strict=True)
        ],
        bin_seconds=bin_seconds,
        environment={
            "place_bin_size": float(place_bin_size),
            "track_graph": session["track_graph"],
            "edge_order": session["linear_edge_order"],
            "edge_spacing": session["linear_edge_spacing"],
        },
        sources={f"{nwb_file_name}:{epoch_name}": "state_space_playground.load_session"},
        description=description,
    )


@dataclass(frozen=True)
class HeldOutSplit:
    """One cross-validation fold of a recording's decode grid.

    Attributes
    ----------
    fold, n_folds : int
    scheme : str
        ``"blocked"`` or ``"interleaved"`` (see :func:`clusterless_high_d.cv.fold_labels`).
    is_held, is_training : NDArray[np.bool_], shape (n_time,)
        Held-out and training decode bins. Unobserved bins are neither.
    runs : list of NDArray[np.intp]
        Contiguous stretches of the fold; each is predicted with its own call. A stretch
        goes straight through its unobserved bins, which are decoded as missing
        (:meth:`missing`) and not scored.
    bin_seconds : float
    """

    fold: int
    n_folds: int
    scheme: str
    is_held: NDArray[np.bool_]
    is_training: NDArray[np.bool_]
    runs: list[NDArray[np.intp]]
    bin_seconds: float

    @classmethod
    def from_recording(
        cls,
        recording: ClusterlessRecording,
        fold: int,
        n_folds: int = 5,
        scheme: str = "blocked",
        chunk_seconds: float = 30.0,
    ) -> HeldOutSplit:
        """Hold out fold ``fold`` of ``n_folds`` (interleaved chunks of ``chunk_seconds``)."""
        if not 0 <= fold < n_folds:
            raise ValueError(f"fold {fold} is outside range({n_folds})")
        if recording.feature_split not in (None, (fold, n_folds, scheme)):
            raise ValueError(
                f"the marks were fitted on the training spikes of {recording.feature_split}, "
                f"which include held-out spikes of {(fold, n_folds, scheme)}"
            )
        labels = fold_labels(
            recording.time.size,
            n_folds,
            scheme,
            chunk_samples=int(chunk_seconds / recording.bin_seconds),
        )
        observed = recording.is_observed
        if observed is None:
            observed = np.ones(recording.time.size, bool)
        is_held = (labels == fold) & observed
        if not is_held.any():
            raise ValueError(f"fold {fold} of {recording.name!r} has no observed time")
        runs = contiguous_runs(labels == fold)
        is_training = (labels != fold) & observed
        return cls(fold, n_folds, scheme, is_held, is_training, runs, recording.bin_seconds)

    @property
    def held_seconds(self) -> float:
        """Held-out time, seconds."""
        return float(self.is_held.sum() * self.bin_seconds)

    @property
    def training_seconds(self) -> float:
        """Training time, seconds."""
        return float(self.is_training.sum() * self.bin_seconds)

    def missing(self, run: NDArray[np.intp]) -> NDArray[np.bool_] | None:
        """Which of a run's bins are unobserved, as ``predict`` takes it (None if none are)."""
        missing = ~self.is_held[run]
        return missing if missing.any() else None

    def spike_bins(self, recording: ClusterlessRecording) -> list[NDArray[np.intp]]:
        """Nearest decode bin of every spike, per electrode.

        Looked up in the grid itself: at clock times near 1.7e9 s a float64 grid is
        spaced 2.00009 ms, not 2 ms, and dividing by ``bin_seconds`` ends a 20-minute
        session 29 bins off.
        """
        between = (recording.time[:-1] + recording.time[1:]) / 2
        return [np.searchsorted(between, s, side="right") for s in recording.spike_times]

    def training_spikes(self, recording: ClusterlessRecording) -> list[NDArray[np.bool_]]:
        """Per electrode, whether each spike falls in a training bin."""
        return [self.is_training[b] for b in self.spike_bins(recording)]

    def run_bounds(
        self, recording: ClusterlessRecording, run: NDArray[np.intp]
    ) -> tuple[float, float]:
        """Time span ``[start, stop)`` covered by a run's decode bins."""
        half = self.bin_seconds / 2
        return float(recording.time[run[0]] - half), float(recording.time[run[-1]] + half)

    def run_spikes(
        self, recording: ClusterlessRecording, run: NDArray[np.intp]
    ) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
        """Spike times and marks of every electrode in one run's observed bins."""
        start, stop = self.run_bounds(recording, run)
        selected = [(s >= start) & (s < stop) for s in recording.spike_times]
        if self.missing(run) is not None:
            bins = self.spike_bins(recording)
            selected = [k & self.is_held[b] for k, b in zip(selected, bins, strict=True)]
        return (
            [s[k] for s, k in zip(recording.spike_times, selected, strict=True)],
            [m[k] for m, k in zip(recording.marks, selected, strict=True)],
        )

    def n_held_spikes(self, recording: ClusterlessRecording) -> int:
        """Spikes inside the held-out runs (all electrodes)."""
        return int(sum(len(s) for run in self.runs for s in self.run_spikes(recording, run)[0]))
