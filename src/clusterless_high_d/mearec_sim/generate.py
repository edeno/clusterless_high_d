"""One seeded MEArec recording of the gio053 probe, written as an NWB file with the real file's layout.

``generate_session(config)`` builds the units from the real recording (``population``), draws their place-field
trains (``spiketrains``), writes each unit's matched template, moved and scaled, into a derived MEArec template
file, runs MEArec ``gen_recordings`` on our trains with that file, applies the NP1.0 ADC offsets and 10-bit
counts block by block (``hardware``), and writes the NWB file (``nwb``) and a manifest. Imports neither JAX nor
``non_local_detector``.

Config (YAML; every key required unless marked optional)::

    session: str                 NWB file stem
    layer: str                   ladder layer; only L0 (sorted copies, independent trains, uncorrelated noise)
    window_s: [lo, hi]           simulated stretch of the real session clock (position and spike times), s
    y_range_um: [lo, hi]         hardware depth range of the units' peak contacts (footprints may spill out of it,
                                 but stay on the in-brain contacts, population.Y_RANGE_UM)
    population: sorted           sorted-unit copies only
    template_library: path       MEArec templates.h5 on the NP1.0 probe (scripts/mearec_build_templates.py)
    inputs:
      real_nwb: path             real NWB file (metadata, units table and position; its voltage is never read)
      unit_match: path           unit_match_by_channel.json
      position: path             position.npz of the extraction (time, xy, speed)
      extraction_work_dir: path  the real extraction's work/ folder (sg*_det.npz); read only to calibrate the noise
    seeds: {templates: int, spiketrains: int, convolution: int, noise: int, ours: int}
    noise:
      mode: uncorrelated
      level_uv: float or null    MEArec noise_level, uV before filtering; null calibrates it (below)
      gain_seconds: float        optional (null level): white noise length for the preprocessing gain
    mearec:
      fs: float                  Hz
      n_jobs: int                MEArec n_jobs (one chunk, so it parallelises template preparation only)
    output:
      folder: path               config copy, manifest.json, fields.npz
      large_folder: path         MEArec memmaps, derived templates, NWB
      min_write_mb_s: float      optional: measure large_folder's write speed first (200 MB, dd with fsync)
      large_folder_fallback: path  optional: used when large_folder writes slower than min_write_mb_s;
                                 without it a slower large_folder stops the run

Seeds: ``ours`` seeds the place-field trains and the noise-gain measurement (``np.random.default_rng``) and the
global ``np.random`` before every MEArec call, which draws from it before applying its own seeds; ``templates``,
``spiketrains``, ``convolution`` and ``noise`` are MEArec's. Template selection and spike-train generation are
bypassed (``template_ids`` over the derived file, ``SpikeTrainGenerator(spiketrains=...)``), so of MEArec's seeds
``convolution`` (each spike's sub-sample jitter copy) and ``noise`` change the voltage.

Rendering: MEArec renders the recording as one chunk. It draws each spike's jitter copy separately in every chunk,
so a spike within a template length of a chunk boundary would get one copy on each side of it (a step); one chunk
keeps MEArec's jitter without that. Our ADC-delay and NWB-writing blocks (``DelayedCounts``) stay chunked.

Noise calibration: the target is the real extraction's own noise SD (``NOISE_ESTIMATOR``) over the y range's
channels, which excludes samples near detections; MEArec's noise is added before the extraction's band-pass and
median reference, so its level is the target over the preprocessing's noise gain, measured on white noise run
through the simulated hardware and the extraction's own preprocessing (``preprocessing_noise_gain``).
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import socket
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

from clusterless_high_d.mearec_sim import provenance
from clusterless_high_d.mearec_sim.hardware import apply_np1_adc_delays, to_counts
from clusterless_high_d.mearec_sim.population import (
    EXTRACT_DIR,
    LOOP_LENGTH_CM,
    Match,
    UnitTarget,
    library_peak_amp_and_y,
    match_templates,
    sorted_unit_targets,
    template_footprint_y_um,
)
from clusterless_high_d.mearec_sim.population import (
    Y_RANGE_UM as IN_BRAIN_Y_UM,
)
from clusterless_high_d.mearec_sim.probe import (
    DROPPED_CHANNELS,
    N_CHANNELS,
    in_brain_channels,
)
from clusterless_high_d.mearec_sim.spiketrains import place_field_trains
from clusterless_high_d.simulation import GRID_CM

SHIFT_STEP_UM = 40.0  # match_templates' step: two 20 um rows, which keeps the contact stagger
ADC_MARGIN_S = 0.5  # real data on each side of a block before the FFT ADC shift (raw_nwb.MARGIN_S)
NOISE_ESTIMATOR = (
    "lowocc/benchmark/extract/extract_shank.py: per kept channel sqrt(diag(cov_ch60)) from work/sg*_det.npz,"
    " i.e. the SD of the preprocessed samples >= 2 ms from every 60 uV detection in the position window (the"
    " per-channel values behind noise_sd_median60); median over the channels with y in [lo, hi)"
)
# MEArec verbose lines that open its stages, for the per-stage timing in the manifest
MEAREC_STAGES = {
    "Padding template edges": "templates",
    "Convolution seed": "convolution",
    "Adding noise": "noise",
}
WRITE_TEST_MB = 200
PACKAGES = (
    "MEArec",
    "MEAutility",
    "neo",
    "quantities",
    "numpy",
    "scipy",
    "h5py",
    "pynwb",
    "hdmf",
    "spikeinterface",
)
# MEArec recordings settings of L0: no filter (the extraction filters), no amplitude modulation, bursting, drift
# or colour; no waveform extraction or overlap annotation (outputs we do not use).
L0_RECORDINGS = {
    "dtype": "float32",
    "filter": False,
    "modulation": "none",
    "bursting": False,
    "shape_mod": False,
    "drifting": False,
    "noise_color": False,
    "sync_rate": None,
    "overlap": False,
    "extract_waveforms": False,
}


def _raw_nwb():
    if str(EXTRACT_DIR) not in sys.path:
        sys.path.append(str(EXTRACT_DIR))
    import raw_nwb

    return raw_nwb


def shift_along_shank(template: NDArray, steps: int) -> NDArray:
    """Move a template ``steps`` multiples of ``SHIFT_STEP_UM`` towards larger hardware y.

    Hardware channel ``e`` sits at y = 20 (e // 2) with a column that repeats every 4 channels, so a 40 um step
    is 4 channels and keeps each contact's column. Contacts moved off the probe are dropped; vacated ones are 0.

    Parameters
    ----------
    template : NDArray, shape (384, n_samples)
        Hardware channel order.
    steps : int

    Returns
    -------
    NDArray, shape (384, n_samples)
    """
    k = int(steps) * int(round(SHIFT_STEP_UM / 20.0)) * 2
    out = np.zeros_like(template)
    if k >= 0:
        out[k:] = template[: N_CHANNELS - k]
    else:
        out[:k] = template[-k:]
    return out


def derive_templates(library: Path, matches: list[Match], out: Path) -> Path:
    """Write a MEArec template file holding one template per match: the library template moved and scaled.

    Soma locations move with the template (MEArec y is hardware y plus a constant); cell types and the library's
    ``info`` (sampling, cut-out, probe) are kept. Template ``i`` of ``out`` is the template of ``matches[i]``.

    Returns
    -------
    Path
        ``out``.
    """
    import MEArec
    from MEArec.generators.templategenerator import TemplateGenerator

    lib = MEArec.load_templates(Path(library), verbose=False)
    templates = np.asarray(lib.templates)
    locations = np.asarray(lib.locations, dtype=float)
    derived = np.stack(
        [m.scale * shift_along_shank(templates[m.template_index], m.shift_rows) for m in matches]
    ).astype(templates.dtype)
    moved = locations[[m.template_index for m in matches]].copy()
    moved[:, 1] += SHIFT_STEP_UM * np.array([m.shift_rows for m in matches])
    info = deepcopy(lib.info)
    info["params"]["n"] = len(matches)
    tempgen = TemplateGenerator(
        temp_dict={
            "templates": derived,
            "locations": moved,
            "rotations": np.asarray(lib.rotations)[[m.template_index for m in matches]],
            "celltypes": np.asarray(lib.celltypes)[[m.template_index for m in matches]],
        },
        info=info,
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    MEArec.save_template_generator(tempgen, Path(out), verbose=False)
    return Path(out)


def simulate_voltage(
    templates_file: Path,
    spike_times: list[NDArray],
    duration_s: float,
    *,
    fs: float,
    noise_mode: str,
    noise_level_uv: float,
    seeds: dict[str, int],
    tmp_folder: Path,
    n_jobs: int = 0,
):
    """MEArec voltage of units firing ``spike_times``, unit ``i`` with template ``i`` of ``templates_file``.

    MEArec places each spike's template so its peak falls on sample ``floor(t fs)`` and picks one of its
    ``n_jitters`` sub-sample-shifted copies at random (convolution seed). The recording is rendered as one chunk
    (module docstring). The global ``np.random`` is seeded with ``seeds["ours"]`` first, because MEArec draws from it
    before applying its own seeds. MEArec's verbose output goes to stdout; the time each stage starts is kept in
    ``recgen.stage_start_s`` (seconds from the call, keys of ``MEAREC_STAGES``).

    Parameters
    ----------
    templates_file : Path
        Derived template file (``derive_templates``), one template per unit.
    spike_times : list of NDArray
        Seconds in ``[0, duration_s)``, one array per unit.
    duration_s : float
    fs : float
        Recording sampling rate, Hz.
    noise_mode, noise_level_uv : str, float
        MEArec ``noise_mode`` and ``noise_level`` (uV SD per sample before any filter).
    seeds : dict
        ``templates``, ``spiketrains``, ``convolution``, ``noise`` and ``ours``.
    tmp_folder : Path
        MEArec's memmap folder.
    n_jobs : int

    Returns
    -------
    MEArec.RecordingGenerator
        ``recordings`` is a float32 memmap, shape (n_samples, 384), uV, hardware channel order.
    """
    import MEArec
    import neo
    import quantities as pq

    trains = [
        neo.SpikeTrain(np.asarray(t, float) * pq.s, t_start=0 * pq.s, t_stop=duration_s * pq.s)
        for t in spike_times
    ]
    params = MEArec.get_default_recordings_params()
    params["recordings"].update(
        L0_RECORDINGS,
        fs=float(fs),
        chunk_duration=float(duration_s),  # one chunk
        noise_mode=noise_mode,
        noise_level=float(noise_level_uv),
    )
    params["seeds"] = {
        k: int(seeds[k]) for k in ("templates", "spiketrains", "convolution", "noise")
    }
    np.random.seed(int(seeds["ours"]))
    clock = _StageClock(sys.stdout)
    with contextlib.redirect_stdout(clock):
        recgen = MEArec.gen_recordings(
            params=params,
            templates=str(templates_file),
            spgen=MEArec.SpikeTrainGenerator(spiketrains=trains),
            tmp_mode="memmap",
            tmp_folder=Path(tmp_folder),
            template_ids=np.arange(len(trains)),
            n_jobs=n_jobs,
            verbose=1,
        )
    recgen.stage_start_s = clock.started
    # MEArec reorders trains by cell type when annotated; ours carry none, so unit i must still be train i
    for i, (ours, theirs) in enumerate(zip(spike_times, recgen.spiketrains, strict=True)):
        if not np.array_equal(np.asarray(ours, float), theirs.times.rescale("s").magnitude):
            raise RuntimeError(f"MEArec changed the order or the times of spike train {i}")
    return recgen


def mearec_stage_seconds(
    stage_start_s: dict[str, float], gen_recordings_s: float
) -> dict[str, float | None]:
    """Wall time of each MEArec stage from the times its ``MEAREC_STAGES`` markers were printed.

    Parameters
    ----------
    stage_start_s : dict
        Stage name to the time its marker first appeared, s from the start of ``gen_recordings``; a stage whose
        marker never appeared is absent.
    gen_recordings_s : float
        Wall time of the whole ``gen_recordings`` call.

    Returns
    -------
    dict
        ``setup``, ``templates``, ``convolution`` and ``noise`` seconds; a stage bounded by a missing marker is
        None.
    """

    def between(start: float | None, stop: float | None) -> float | None:
        return None if start is None or stop is None else stop - start

    start = stage_start_s.get
    return {
        "setup": start("templates"),
        "templates": between(start("templates"), start("convolution")),
        "convolution": between(start("convolution"), start("noise")),
        "noise": between(start("noise"), gen_recordings_s),
    }


class _StageClock(io.TextIOBase):
    """A stdout pass-through that keeps the time each ``MEAREC_STAGES`` line first appears, s from creation."""

    def __init__(self, stream):
        self.stream, self.t0, self.started = stream, time.perf_counter(), {}

    def write(self, text: str) -> int:
        for marker, stage in MEAREC_STAGES.items():
            if marker in text and stage not in self.started:
                self.started[stage] = time.perf_counter() - self.t0
        return self.stream.write(text)

    def flush(self) -> None:
        self.stream.flush()


class DelayedCounts:
    """``read_chunk`` for ``nwb.write_simulated_nwb``: NP1.0 ADC offsets and 10-bit counts, block by block.

    Each block is delayed together with ``margin_s`` of the neighbouring voltage on each side (less at the ends of
    the recording, where ``apply_np1_adc_delays`` reflects), then trimmed and rounded. ``n_clipped`` counts the
    samples outside the 10-bit range over all calls.

    Parameters
    ----------
    voltage : NDArray, shape (n_samples, 384)
        uV at the nominal sample times, hardware order (MEArec's memmap).
    fs : float
    uv_per_count : float
    margin_s : float
    """

    def __init__(
        self, voltage: NDArray, fs: float, uv_per_count: float, margin_s: float = ADC_MARGIN_S
    ):
        self.voltage, self.fs, self.uv_per_count = voltage, float(fs), float(uv_per_count)
        self.margin = int(round(margin_s * fs))
        self.n_clipped = 0

    def delayed(self, start: int, stop: int) -> NDArray[np.float64]:
        """Voltage at each channel's ADC sampling instant for samples [start, stop), shape (stop - start, 384)."""
        lo, hi = max(start - self.margin, 0), min(stop + self.margin, self.voltage.shape[0])
        return apply_np1_adc_delays(self.voltage[lo:hi], self.fs)[start - lo : stop - lo]

    def __call__(self, start: int, stop: int) -> NDArray[np.int16]:
        counts, n_clipped = to_counts(self.delayed(start, stop), self.uv_per_count)
        self.n_clipped += n_clipped
        return counts


def real_noise_sd_uv(work_dir: Path, y_range_um: tuple[float, float]) -> dict[str, object]:
    """The real extraction's noise SD of each kept channel with y in ``[lo, hi)``, and their median.

    ``NOISE_ESTIMATOR``: ``sqrt(diag(cov_ch60))`` of each ``sg*_det.npz`` in the extraction's ``work`` folder, whose
    rows follow its ``channel_ids`` and ``channel_locations`` (kept channels only).

    Returns
    -------
    dict
        ``median_sd_uv`` over channels, ``per_channel_sd_uv`` keyed by hardware channel, and ``input_sha256``:
        file name to SHA-256 of each ``sg*_det.npz`` that has a channel in the range.
    """
    per_channel, digests = {}, {}
    for det in sorted(Path(work_dir).glob("sg*_det.npz")):
        with np.load(det) as z:
            y = z["channel_locations"][:, 1]
            sd = np.sqrt(np.diag(z["cov_ch60"]))
            ids = z["channel_ids"]
        keep = (y >= y_range_um[0]) & (y < y_range_um[1])
        per_channel.update({int(c): float(v) for c, v in zip(ids[keep], sd[keep], strict=True)})
        if keep.any():
            digests[det.name] = provenance.file_digest(det)
    if not per_channel:
        raise ValueError(f"no channel of {work_dir}/sg*_det.npz has y in {y_range_um}")
    return {
        "median_sd_uv": float(np.median(list(per_channel.values()))),
        "per_channel_sd_uv": per_channel,
        "input_sha256": digests,
    }


def preprocessing_noise_gain(
    sigma_uv: float,
    fs: float,
    uv_per_count: float,
    y_range_um: tuple[float, float],
    *,
    seconds: float,
    rng: np.random.Generator,
    reference: bool = True,
) -> float:
    """SD after the extraction's preprocessing over the SD of white noise added before the hardware.

    White noise of SD ``sigma_uv`` on all 384 channels goes through the simulated NP1.0 hardware (ADC offsets,
    10-bit counts) and the extraction's preprocessing (``raw_nwb.filter_and_reference``: band-pass, phase-shift
    correction, median of the in-brain channels of ``y_range_um`` minus channel 191 — the resolver's reference
    for a simulated file); the gain is the median over those channels of the SD, away from the ends, divided by
    ``sigma_uv``. The noise is all there is, so the SD is the extraction's estimator (``NOISE_ESTIMATOR``) here. ``reference=False`` leaves the median reference out.
    """
    raw_nwb = _raw_nwb()
    n = int(round(seconds * fs))
    x = rng.normal(0.0, sigma_uv, (n, N_CHANNELS))
    counts, _ = to_counts(apply_np1_adc_delays(x, fs), uv_per_count)
    channels = in_brain_channels(tuple(y_range_um), drop=DROPPED_CHANNELS)
    out = raw_nwb.filter_and_reference(
        counts,
        uv_per_count,
        raw_nwb.bandpass_sos([300.0, 6000.0], fs),
        channels if reference else None,
        raw_nwb.np1_sample_shifts(N_CHANNELS),
    )
    edge = int(round(raw_nwb.MARGIN_S * fs))
    y = out[edge : n - edge][:, channels]
    return float(np.median(y.std(axis=0)) / sigma_uv)


def write_speed_mb_s(folder: Path, n_mb: int = WRITE_TEST_MB) -> float:
    """Write speed of ``folder``: ``dd`` of ``n_mb`` MB of zeros with fsync, timed; the file is removed."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / ".write_speed_test"
    t0 = time.perf_counter()
    subprocess.run(
        ["dd", "if=/dev/zero", f"of={target}", "bs=1M", f"count={n_mb}", "conv=fsync"],
        check=True,
        capture_output=True,
    )
    elapsed = time.perf_counter() - t0
    target.unlink()
    return n_mb * 1.048576 / elapsed


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _load_targets(config: dict) -> tuple[list[UnitTarget], dict[str, NDArray]]:
    import h5py

    inputs = config["inputs"]
    rows = json.loads(Path(inputs["unit_match"]).read_text())["units"]
    lo, hi = config["y_range_um"]
    wanted = [r["unit"] for r in rows if lo <= r["peak_y_um"] <= hi]
    with h5py.File(inputs["real_nwb"], "r") as f:
        times, index = f["units/spike_times"][:], f["units/spike_times_index"][:]
    starts = np.r_[0, index[:-1]]
    spikes = {u: times[starts[u] : index[u]] for u in wanted}
    position = dict(np.load(inputs["position"]))
    targets = sorted_unit_targets(
        Path(inputs["unit_match"]),
        spikes,
        position["time"],
        position["xy"][:, 0],
        speed_cm_s=position["speed"],
        y_range_um=(lo, hi),
    )
    return targets, position


def _large_folder(output: dict) -> tuple[Path, float | None]:
    large = Path(output["large_folder"])
    threshold = output.get("min_write_mb_s")
    if threshold is None:
        return large, None
    speed = write_speed_mb_s(large)
    _log(f"write speed of {large}: {speed:.2f} MB/s (threshold {threshold})")
    if speed >= threshold:
        return large, speed
    if output.get("large_folder_fallback") is None:
        raise RuntimeError(f"{large} writes at {speed:.2f} MB/s, below min_write_mb_s {threshold}")
    return Path(output["large_folder_fallback"]), speed


def generate_session(config: Path, allow_uncommitted: bool = False) -> Path:
    """Simulate the session a config describes (module docstring) and return the NWB file's path.

    Writes ``output.folder``/config.yaml (a copy), fields.npz (each unit's place field) and manifest.json
    (versions, seeds, input digests, git state, host, config, noise calibration, per-unit table, clipping,
    timings, peak memory and the extrapolation to the full session), and the NWB file under the large folder.

    Parameters
    ----------
    config : Path
    allow_uncommitted : bool, optional
        Run although this package (``clusterless_high_d.mearec_sim``) has uncommitted changes; without it the
        run is refused before any work (``provenance.require_committed``). The manifest's ``git`` records the
        changed paths and the diff's digest either way.
    """
    import MEArec

    provenance.require_committed(Path(__file__).parent, allow=allow_uncommitted)

    from clusterless_high_d.mearec_sim.nwb import BUFFER_SAMPLES, write_simulated_nwb

    t_start = time.perf_counter()
    timings = {}
    config_path = Path(config)
    cfg = yaml.safe_load(config_path.read_text())
    if cfg["layer"] != "L0" or cfg["population"] != "sorted":
        raise ValueError(
            f"layer {cfg['layer']}, population {cfg['population']}: only L0 sorted is implemented"
        )
    out = Path(cfg["output"]["folder"])
    out.mkdir(parents=True, exist_ok=True)
    if config_path.resolve() != (out / "config.yaml").resolve():
        shutil.copyfile(config_path, out / "config.yaml")
    large, write_speed = _large_folder(cfg["output"])
    large.mkdir(parents=True, exist_ok=True)
    seeds = {k: int(v) for k, v in cfg["seeds"].items()}
    rng = np.random.default_rng(seeds["ours"])
    fs = float(cfg["mearec"]["fs"])
    window = tuple(float(v) for v in cfg["window_s"])
    y_range = tuple(float(v) for v in cfg["y_range_um"])
    duration = window[1] - window[0]
    real_nwb = Path(cfg["inputs"]["real_nwb"])
    raw_nwb = _raw_nwb()
    uv_per_count = raw_nwb.series_info(str(real_nwb), "acquisition/ElectricalSeries")[
        "uv_per_count"
    ]

    t0 = time.perf_counter()
    targets, position = _load_targets(cfg)
    library = MEArec.load_templates(Path(cfg["template_library"]), verbose=False)
    library_fs = 1000.0 / library.info["params"]["dt"]  # MEArec stores dt in ms
    lib_templates = np.asarray(library.templates)
    peak_amp, peak_y = library_peak_amp_and_y(lib_templates, library_fs)
    matches = match_templates(
        peak_y,
        peak_amp,
        targets,
        footprint_y_um=template_footprint_y_um(lib_templates),
        y_range_um=IN_BRAIN_Y_UM,  # footprints may spill out of the blocks, not off the in-brain contacts
    )
    derived_file = derive_templates(
        Path(cfg["template_library"]), matches, large / "derived_templates.h5"
    )
    derived_amp, derived_y = library_peak_amp_and_y(
        np.asarray(MEArec.load_templates(derived_file, verbose=False).templates), library_fs
    )
    timings["targets_and_templates_s"] = time.perf_counter() - t0
    _log(f"{len(targets)} units; {sum(m.within_limits for m in matches)} matched within limits")

    t0 = time.perf_counter()
    in_window = (position["time"] >= window[0]) & (position["time"] <= window[1])
    trains = place_field_trains(
        targets,
        position["xy"][in_window, 0],
        position["time"][in_window],
        speed_cm_s=position["speed"][in_window],
        length_cm=LOOP_LENGTH_CM,
        rng=rng,
    )
    spike_times = [t[(t - window[0]) < duration] - window[0] for t in trains.spike_times]
    np.savez(
        out / "fields.npz",
        unit_id=np.array([t.unit_id for t in targets]),
        fields=trains.fields,
        achieved_information_bits=trains.achieved_information_bits,
        running_occupancy=trains.running_occupancy,
        grid_cm=GRID_CM,
        length_cm=LOOP_LENGTH_CM,
    )
    timings["spike_trains_s"] = time.perf_counter() - t0

    noise_cfg = cfg["noise"]
    calibration = None
    t0 = time.perf_counter()
    if noise_cfg["level_uv"] is None:
        target = real_noise_sd_uv(Path(cfg["inputs"]["extraction_work_dir"]), y_range)
        gain_rng = np.random.default_rng([seeds["ours"], 1])
        # measure the gain near the answer (band-pass gain ~0.6), so quantization weighs as it will
        probe_sigma = target["median_sd_uv"] / 0.6
        gain = preprocessing_noise_gain(
            probe_sigma, fs, uv_per_count, y_range, seconds=noise_cfg["gain_seconds"], rng=gain_rng
        )
        noise_level = target["median_sd_uv"] / gain
        predicted = noise_level * preprocessing_noise_gain(
            noise_level, fs, uv_per_count, y_range, seconds=noise_cfg["gain_seconds"], rng=gain_rng
        )
        calibration = {
            "target_sd_uv": target["median_sd_uv"],
            "target_per_channel_sd_uv": target["per_channel_sd_uv"],
            "estimator": NOISE_ESTIMATOR,
            "estimator_input": str(Path(cfg["inputs"]["extraction_work_dir"]).resolve()),
            "estimator_input_sha256": target["input_sha256"],
            "gain": gain,
            "gain_measured_at_uv": probe_sigma,
            "mearec_noise_level_uv": noise_level,
            "predicted_preprocessed_sd_uv": predicted,
        }
        _log(
            f"noise: target {target['median_sd_uv']:.3f} uV, gain {gain:.4f}, MEArec level {noise_level:.3f} uV"
        )
    else:
        noise_level = float(noise_cfg["level_uv"])
    timings["noise_calibration_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    tmp_folder = large / "mearec_tmp"
    recgen = simulate_voltage(
        derived_file,
        spike_times,
        duration,
        fs=fs,
        noise_mode=noise_cfg["mode"],
        noise_level_uv=noise_level,
        seeds=seeds,
        tmp_folder=tmp_folder,
        n_jobs=int(cfg["mearec"]["n_jobs"]),
    )
    timings["gen_recordings_s"] = time.perf_counter() - t0
    peak_after_mearec_mb = provenance.peak_rss_mb()
    n_jitters = int(recgen.info["templates"]["n_jitters"])
    n_samples = recgen.recordings.shape[0]
    _log(f"gen_recordings: {n_samples} samples in {timings['gen_recordings_s']:.1f} s")

    t0 = time.perf_counter()
    nwb_path = large / f"{cfg['session']}.nwb"
    reader = DelayedCounts(recgen.recordings, fs, uv_per_count)
    write_simulated_nwb(
        nwb_path,
        reader,
        n_samples,
        fs=fs,
        uv_per_count=uv_per_count,
        real_nwb=real_nwb,
        window_s=window,
        sorted_units=list(zip(targets, spike_times, strict=True)),
        unsorted_units=[],
    )
    timings["delay_and_write_s"] = time.perf_counter() - t0
    _log(f"NWB written in {timings['delay_and_write_s']:.1f} s; {reader.n_clipped} samples clipped")
    timings["mearec_stages_s"] = mearec_stage_seconds(
        recgen.stage_start_s, timings["gen_recordings_s"]
    )
    mearec_info = {
        "recordings": {k: _plain(v) for k, v in recgen.info["recordings"].items()},
        "templates": {k: _plain(v) for k, v in recgen.info["templates"].items()},
        "seeds": {k: _plain(v) for k, v in recgen.info["seeds"].items()},
    }
    n_clipped = reader.n_clipped
    del reader, recgen
    shutil.rmtree(tmp_folder, ignore_errors=True)
    timings["total_s"] = time.perf_counter() - t_start

    units = []
    for i, (t, m) in enumerate(zip(targets, matches, strict=True)):
        units.append(
            {
                **asdict(t),
                "match": asdict(m),
                "celltype": str(np.asarray(library.celltypes)[m.template_index]),
                "derived_peak_y_um": float(derived_y[i]),
                "derived_peak_amp_uv": float(derived_amp[i]),
                "achieved_information_bits": float(trains.achieved_information_bits[i]),
                "n_spikes": int(len(spike_times[i])),
            }
        )
    real_stat = real_nwb.stat()
    manifest = {
        "session": cfg["session"],
        "layer": cfg["layer"],
        "config": cfg,
        "config_sha256": provenance.file_digest(out / "config.yaml"),
        "git": provenance.git_state(Path(__file__)) | {"uncommitted_allowed": allow_uncommitted},
        "versions": provenance.package_versions(PACKAGES),
        "seeds": {
            **{k: v for k, v in seeds.items() if k != "ours"},
            "ours": {
                "value": seeds["ours"],
                "use": "np.random.default_rng: place-field trains; [ours, 1]: noise-gain measurement",
            },
            "numpy_global": {
                "value": seeds["ours"],
                "use": "np.random.seed before MEArec.gen_recordings (MEArec draws from it before its own seeds)",
            },
        },
        "inputs": {
            "template_library": {
                "path": str(Path(cfg["template_library"]).resolve()),
                "sha256": provenance.file_digest(Path(cfg["template_library"])),
            },
            "unit_match": {
                "path": cfg["inputs"]["unit_match"],
                "sha256": provenance.file_digest(Path(cfg["inputs"]["unit_match"])),
            },
            "position": {
                "path": cfg["inputs"]["position"],
                "sha256": provenance.file_digest(Path(cfg["inputs"]["position"])),
            },
            "real_nwb": {
                "path": str(real_nwb),
                "size_bytes": real_stat.st_size,
                "mtime": real_stat.st_mtime,
            },
            "extraction_raw_nwb.py": {
                "path": str(EXTRACT_DIR / "raw_nwb.py"),
                "sha256": provenance.file_digest(EXTRACT_DIR / "raw_nwb.py"),
            },
        },
        "outputs": {
            "folder": str(out.resolve()),
            "large_folder": str(large.resolve()),
            "nwb": str(nwb_path.resolve()),
            "nwb_bytes": nwb_path.stat().st_size,
            "derived_templates": str(derived_file.resolve()),
            "derived_templates_sha256": provenance.file_digest(derived_file),
            "fields": str((out / "fields.npz").resolve()),
            "mearec_tmp_folder": str(tmp_folder.resolve()),
        },
        "host": socket.gethostname(),
        "host_resources": provenance.host_resources(),
        "large_folder_write_speed_mb_s": write_speed,
        "mearec": mearec_info,
        "mearec_l0_settings": L0_RECORDINGS,
        "rendering": {
            "mearec_chunk_duration_s": duration,
            "mearec_chunks": 1,
            "n_jitters": n_jitters,
            "write_buffer_samples": BUFFER_SAMPLES,
        },
        "noise": {
            "mode": noise_cfg["mode"],
            "mearec_noise_level_uv": noise_level,
            "calibration": calibration,
        },
        "uv_per_count": uv_per_count,
        "adc_margin_s": ADC_MARGIN_S,
        "n_samples": int(n_samples),
        "fs": fs,
        "duration_s": duration,
        "n_units": len(targets),
        "n_within_limits": int(sum(m.within_limits for m in matches)),
        "n_spikes": int(sum(len(s) for s in spike_times)),
        "units": units,
        "n_clipped": int(n_clipped),
        "timings_s": timings,
        "peak_rss_mb": provenance.peak_rss_mb(),
        "peak_rss_mb_after_gen_recordings": peak_after_mearec_mb,
        "extrapolation": extrapolate(
            timings,
            n_samples=n_samples,
            n_units=len(targets),
            n_units_full=len(json.loads(Path(cfg["inputs"]["unit_match"]).read_text())["units"]),
            fs=fs,
        ),
    }
    (out / "manifest.json").write_text(json.dumps(_plain(manifest), indent=2))
    return nwb_path


FULL_DURATION_S = 727.08  # the extraction window's position span (gio053, 0-727.1 s)


def single_chunk_ram_gb(n_samples: int, n_units: int) -> dict[str, float]:
    """In-memory arrays of MEArec's one-chunk rendering at its largest, GB, from its code (MEArec 1.11.0).

    Convolution holds the padded chunk (384 channels) and spike traces (one column per unit) in float32, then a
    float32 copy of each when returning and another when adding into the memmaps: about 3 x 4 bytes per sample
    and channel plus 2 x 4 per sample and unit. Uncorrelated noise holds ``noise_level * randn`` in float64 (the
    product and its operand, 16 bytes per sample and channel), then two float32 copies after the operand is freed.
    Memmap pages the process touches are on top of this (``memmap_gb``; file-backed, reclaimable).
    """
    gb = 1e-9
    return {
        "convolution_gb": (3 * 4 * N_CHANNELS + 2 * 4 * n_units) * n_samples * gb,
        "noise_gb": 16 * N_CHANNELS * n_samples * gb,
        "memmap_gb": (2 * 4 * N_CHANNELS + 4 * n_units) * n_samples * gb,
    }


def extrapolate(
    timings: dict, *, n_samples: int, n_units: int, n_units_full: int, fs: float
) -> dict[str, object]:
    """Wall time, memory and disk of the same run at the full window on the whole in-brain shank, from this run.

    MEArec computes all 384 channels at any y range, so channel count does not scale. Per MEArec stage: setup is
    fixed, template preparation scales with units, convolution with duration x units (spikes), noise with
    duration; the ADC delay and write stage scales with duration. The full shank's unit count is the sorted units
    only; the unsorted population is not sized yet. Memory is ``single_chunk_ram_gb`` at the full size, with its
    value at this run's size given next to the measured peak to check it. ``gen_recordings_s`` is None when a
    MEArec stage time is (``mearec_stage_seconds``).
    """
    n_full = int(round(FULL_DURATION_S * fs))
    d, u = n_full / n_samples, n_units_full / n_units
    stage = timings["mearec_stages_s"]
    gen = (
        None
        if None in stage.values()
        else stage["setup"]
        + stage["templates"] * u
        + stage["convolution"] * d * u
        + stage["noise"] * d
    )
    gb = 1e-9
    return {
        "full_duration_s": FULL_DURATION_S,
        "duration_factor": d,
        "unit_factor_sorted_only": u,
        "assumptions": [
            "no channel factor: all 384 channels are simulated and written at any y range",
            "MEArec setup fixed, templates x units, convolution x duration x units, noise x duration",
            "delay and write x duration",
            "unsorted (hash) units not included",
        ],
        "gen_recordings_s": gen,
        "delay_and_write_s": timings["delay_and_write_s"] * d,
        "noise_calibration_s": timings["noise_calibration_s"],
        "ram_gb_this_run": single_chunk_ram_gb(n_samples, n_units),
        "ram_gb_full": single_chunk_ram_gb(n_full, n_units_full),
        "disk_gb": {
            "mearec_recordings_memmap": n_full * N_CHANNELS * 4 * gb,
            "mearec_noise_memmap": n_full * N_CHANNELS * 4 * gb,
            "mearec_spike_traces_memmap": n_full * n_units_full * 4 * gb,
            "nwb": n_full * N_CHANNELS * 2 * gb,
        },
    }


def _plain(value):
    """``value`` with NumPy and quantities values turned into JSON types."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(np.asarray(value).tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)
