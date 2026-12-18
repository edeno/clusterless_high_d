"""Check a simulated session's extraction against the planted truth.

usage: python scripts/sim_truth_report.py RUN_DIR

RUN_DIR is the extraction's session folder (``<DATA_ROOT>/<session>``, written by ``public/extract/run_public.sh``)
after ``compare_sorted.py`` and ``unit_match_by_channel.py`` have run on the simulated NWB, whose ``units`` table is
the planted truth. The NWB, its ``manifest.json`` and the targets come from ``RUN_DIR/spec.yaml``
(``recording.raw_nwb``). Writes ``RUN_DIR/truth.json``:

``recall``      spike-weighted fraction of planted spikes with a 60 uV detection within 0.5 ms on the unit's
                stream (``compare_sorted.json`` ``found_low``) and near its peak channel after the coincidence
                filter (``unit_match_by_channel.json`` ``found_thr60``), for all units with 50+ spikes and for
                those whose target amplitude is at least ``BIG_UNIT_UV``.
``units``       per unit: target and measured depth and amplitude, errors, and whether each is within
                ``DEPTH_TOL_UM`` / ``AMP_TOL``. Targets are the manifest's ``peak_y_um`` / ``amp_uv`` (the real
                unit's); ``derived_*`` are the built template's. Measured: ``unit_match_by_channel.json``
                (spike-triggered average on the preprocessed voltage).
``noise``       per kept channel, SD of the preprocessed voltage (``sqrt(diag(cov_ch60))`` of ``work/sg*_det.npz``)
                against the manifest's target, and the same for the median.
``double_detections``  planted spikes with two detections on the SAME channel of one stream within 0.5 ms
                (``work/sg*_det.npz``, before the window and coincidence filters). ``same_channel_isolated`` counts
                those with no other planted spike within 1 ms. A measurement with no pass/fail: the detector makes every
                local peak a detection, and the real recording has same-channel pairs at the same rate
                (``scripts/sim_duplicate_report.py`` compares the two and attributes the sim's to templates).
``detection_multiplicity``  fraction of detections followed by another on the same stream within 0.5 ms (any
                channel), for the simulated session and, with the same code, the real session's detections over the
                same time window and depth range (``manifest.config.inputs.extraction_work_dir``). No pass/fail.
``clip_overlap``  of the 60 uV clips (``cache_thr60.npz``, samples ``s - 14 .. s + 13`` as ``extract_shank.py``
                cuts them), the fraction holding a planted spike other than the one the detection is of, and
                the fraction holding another detection on the same stream.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml

from clusterless_high_d.comparison.provenance import run_provenance
from clusterless_high_d.mearec_sim.provenance import file_digest

TOL_S = 0.5e-3  # detection match tolerance of compare_sorted.py / unit_match_by_channel.py
ISOLATION_S = 1e-3  # a second planted spike this close explains a second detection
CLIP_BEFORE, CLIP_AFTER = 14, 14  # extract_shank.py: clip = samples s - 14 .. s + 13
BIG_UNIT_UV = 100.0
DEPTH_TOL_UM = 20.0
AMP_TOL = 0.10
NOISE_TOL = 0.10


def _count_within(
    sorted_times: np.ndarray, centres: np.ndarray, lo: float, hi: float
) -> np.ndarray:
    """Number of ``sorted_times`` in ``[centre + lo, centre + hi]`` for each centre; ``(len(centres),)`` ints."""
    left = np.searchsorted(sorted_times, centres + lo, side="left")
    right = np.searchsorted(sorted_times, centres + hi, side="right")
    return right - left


def recall_summary(
    rows: list[dict[str, Any]], key: str, target_amp: dict[int, float]
) -> dict[str, Any]:
    """Spike-weighted mean of ``row[key]`` over all rows and over rows whose unit's target amplitude is large.

    Parameters
    ----------
    rows : list of dict
        Per-unit rows with ``unit`` (row index of the units table), ``n_spikes`` and ``key``.
    key : str
        The recall field.
    target_amp : dict
        Row index of the units table to the unit's target amplitude (uV).
    """

    def weighted(sel: list[dict[str, Any]]) -> dict[str, Any]:
        n = np.array([r["n_spikes"] for r in sel], float)
        v = np.array([r[key] for r in sel], float)
        return {
            "n_units": len(sel),
            "n_spikes": int(n.sum()),
            "recall": float(np.sum(n * v) / n.sum()) if len(sel) else None,
        }

    big = [r for r in rows if target_amp[r["unit"]] >= BIG_UNIT_UV]
    return {"all_units": weighted(rows), f"units_ge_{BIG_UNIT_UV:g}_uv": weighted(big)}


def unit_table(
    unit_match: list[dict[str, Any]],
    compare: list[dict[str, Any]],
    manifest_units: dict[int, dict[str, Any]],
    unit_ids: np.ndarray,
) -> list[dict[str, Any]]:
    """Per-unit target against measurement, ``unit_match_by_channel.json`` rows joined to the manifest.

    ``unit_ids[row]`` is the units-table id of row ``row``; ``manifest_units[id]`` that unit's manifest entry.
    """
    found_low = {r["unit"]: r["found_low"] for r in compare}
    table = []
    for r in unit_match:
        m = manifest_units[int(unit_ids[r["unit"]])]
        depth_err = r["peak_y_um"] - m["peak_y_um"]
        amp_err = r["avg_amp_uv"] / m["amp_uv"] - 1.0
        table.append(
            {
                "row": r["unit"],
                "unit_id": int(unit_ids[r["unit"]]),
                "n_spikes": r["n_spikes"],
                "target_peak_y_um": m["peak_y_um"],
                "derived_peak_y_um": m["derived_peak_y_um"],
                "measured_peak_y_um": r["peak_y_um"],
                "depth_error_um": depth_err,
                "depth_error_vs_derived_um": r["peak_y_um"] - m["derived_peak_y_um"],
                "depth_ok": abs(depth_err) <= DEPTH_TOL_UM,
                "target_amp_uv": m["amp_uv"],
                "derived_amp_uv": m["derived_peak_amp_uv"],
                "measured_amp_uv": r["avg_amp_uv"],
                "amp_relative_error": amp_err,
                "amp_relative_error_vs_derived": r["avg_amp_uv"] / m["derived_peak_amp_uv"] - 1.0,
                "amp_ok": abs(amp_err) <= AMP_TOL,
                "found_thr60": r["found_thr60"],
                "found_low_on_stream": found_low.get(r["unit"]),
            }
        )
    return table


def noise_check(work_dir: Path, target_per_channel: dict[str, float]) -> dict[str, Any]:
    """SD of the preprocessed voltage per kept channel against the target, from ``work/sg*_det.npz``.

    Returns
    -------
    dict
        ``per_channel`` (channel -> measured, target, relative error), ``median`` and ``max_abs_relative_error``.
    """
    measured: dict[int, float] = {}
    for det in sorted(Path(work_dir).glob("sg*_det.npz")):
        with np.load(det) as z:
            sd = np.sqrt(np.diag(z["cov_ch60"]))
            measured.update({int(c): float(v) for c, v in zip(z["channel_ids"], sd, strict=True)})
    target = {int(c): float(v) for c, v in target_per_channel.items()}
    if set(measured) != set(target):
        raise ValueError(
            f"kept channels differ: measured-only {sorted(set(measured) - set(target))}, "
            f"target-only {sorted(set(target) - set(measured))}"
        )
    channels = sorted(measured)
    m = np.array([measured[c] for c in channels])
    t = np.array([target[c] for c in channels])
    rel = m / t - 1.0
    return {
        "per_channel": {
            str(c): {
                "measured_sd_uv": float(a),
                "target_sd_uv": float(b),
                "relative_error": float(e),
            }
            for c, a, b, e in zip(channels, m, t, rel, strict=True)
        },
        "median_measured_sd_uv": float(np.median(m)),
        "median_target_sd_uv": float(np.median(t)),
        "median_relative_error": float(np.median(m) / np.median(t) - 1.0),
        "max_abs_relative_error": float(np.abs(rel).max()),
        "n_channels_outside_tol": int(np.sum(np.abs(rel) > NOISE_TOL)),
        "tolerance": NOISE_TOL,
    }


ALL_TIME = (-np.inf, np.inf)
ANY_DEPTH = (-np.inf, np.inf)


def load_stream(
    path: Path, window: tuple[float, float] = ALL_TIME, y_range_um: tuple[float, float] = ANY_DEPTH
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detections of one ``work/sg*_det.npz`` in ``[window]`` whose peak channel has y in ``[y_range_um)``.

    Returns
    -------
    time, channel, amp : ndarray, shape (n_kept,)
        Detection times (s, in file order), hardware channel id of the peak channel, and peak amplitude (uV).
    """
    with np.load(path) as z:
        t = z["time"]
        peak = z["peak_channel"]  # index into all_channel_ids / all_channel_locations
        y = z["all_channel_locations"][peak, 1]
        keep = (t >= window[0]) & (t <= window[1]) & (y >= y_range_um[0]) & (y < y_range_um[1])
        return t[keep], z["all_channel_ids"][peak][keep], z["peak_amp"][keep]


def isolated_in_window(
    planted: np.ndarray, window: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Which planted spikes are inside the window, and which of those have no other planted spike within 1 ms.

    Parameters
    ----------
    planted : ndarray, shape (n_spikes,)
        Sorted planted spike times (s), all units pooled.

    Returns
    -------
    inside, isolated : ndarray of bool, shape (n_spikes,)
        ``isolated`` implies ``inside``; neighbours are counted over all of ``planted``, window or not.
    """
    inside = (planted >= window[0]) & (planted <= window[1])
    neighbours = _count_within(planted, planted, -ISOLATION_S, ISOLATION_S) - 1
    return inside, inside & (neighbours == 0)


def same_channel_duplicates(
    times: np.ndarray, channel: np.ndarray, spikes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Which spikes have two detections on one channel within 0.5 ms, and how many detections are near each.

    Parameters
    ----------
    times, channel : ndarray, shape (n_detections,)
        Detection times (s) and peak-channel ids of one stream.
    spikes : ndarray, shape (n_spikes,)
        Planted spike times (s).

    Returns
    -------
    duplicated : ndarray of bool, shape (n_spikes,)
    n_near : ndarray of int, shape (n_spikes,)
        Detections within 0.5 ms of each spike, on any channel.
    """
    order = np.argsort(times, kind="stable")
    times, channel = times[order], channel[order]
    lo = np.searchsorted(times, spikes - TOL_S, side="left")
    hi = np.searchsorted(times, spikes + TOL_S, side="right")
    n = hi - lo
    multi = np.flatnonzero(n >= 2)
    spike_of = np.repeat(multi, n[multi])  # one row per (spike, detection within tolerance)
    det_of = np.concatenate([np.arange(lo[k], hi[k]) for k in multi]) if len(multi) else multi
    keys, counts = np.unique(
        np.column_stack([spike_of, channel[det_of]]), axis=0, return_counts=True
    )
    duplicated = np.zeros(len(spikes), bool)
    duplicated[keys[counts >= 2][:, 0]] = True
    return duplicated, n


def double_detections(
    streams: dict[int, tuple[np.ndarray, np.ndarray]],
    planted: np.ndarray,
    window: tuple[float, float],
) -> dict[str, Any]:
    """Planted spikes with two detections on the same channel of one stream within 0.5 ms.

    The extraction makes every local peak its own detection, so one planted spike legitimately gives detections
    on several channels of a stream (see :func:`detection_multiplicity`); two on one channel is a duplicate.

    Parameters
    ----------
    streams : dict
        Sort group to ``(time, channel)``: sorted detection times (s), ``(n_detections,)``, and the hardware
        channel id of each detection's peak channel, ``(n_detections,)``; before the coincidence filter.
    planted : ndarray, shape (n_spikes,)
        Sorted planted spike times (s), all units pooled.
    window : (float, float)
        The position window (s); planted spikes outside it are not counted.

    Returns
    -------
    dict
        ``same_channel_isolated`` (spikes with no other planted spike within 1 ms),
        ``same_channel`` (all spikes), and the same per stream.
    """
    inside, isolated_all = isolated_in_window(planted, window)
    spikes, isolated = planted[inside], isolated_all[inside]
    out: dict[str, Any] = {"n_planted_spikes": int(len(spikes)), "per_stream": {}}
    total = total_isolated = 0
    for sg, (times, channel) in streams.items():
        dup, n = same_channel_duplicates(times, channel, spikes)
        out["per_stream"][str(sg)] = {
            "same_channel": int(dup.sum()),
            "same_channel_isolated": int((dup & isolated).sum()),
            "any_channel_twice_or_more": int((n >= 2).sum()),
            "max_detections_within_tol": int(n.max()) if len(n) else 0,
        }
        total += int(dup.sum())
        total_isolated += int((dup & isolated).sum())
    out.update(
        same_channel=total,
        same_channel_isolated=total_isolated,
    )
    return out


def detection_multiplicity(
    work_dir: Path, window: tuple[float, float], y_range_um: tuple[float, float]
) -> dict[str, Any]:
    """Fraction of detections followed by another on the same stream within 0.5 ms.

    Reads every ``sg*_det.npz`` of ``work_dir``; keeps detections in ``[window]`` whose peak channel has y in
    ``[y_range_um)`` and counts, among those, the ones whose next detection on the stream is within 0.5 ms
    (any channel). The same code runs on the simulated and the real session, so the streams' boundaries are each
    session's own (the real session's 320 um blocks do not align with the simulated depth range).

    Returns
    -------
    dict
        ``per_stream`` (n detections kept, fraction followed) and the pooled ``fraction_followed``.
    """
    out: dict[str, Any] = {
        "window_s": list(window),
        "y_range_um": list(y_range_um),
        "per_stream": {},
    }
    n_all = n_followed = 0
    for path in sorted(Path(work_dir).glob("sg*_det.npz")):
        t = np.sort(load_stream(path, window, y_range_um)[0])
        if len(t) < 2:
            continue
        followed = int(np.sum(np.diff(t) <= TOL_S))
        out["per_stream"][path.stem.split("_")[0]] = {
            "n_detections": int(len(t)),
            "fraction_followed": followed / len(t),
        }
        n_all += len(t)
        n_followed += followed
    out.update(n_detections=n_all, fraction_followed=n_followed / n_all if n_all else None)
    return out


def clip_overlap(
    clip_times: dict[int, np.ndarray], planted: np.ndarray, fs: float
) -> dict[str, Any]:
    """Fraction of clips holding another planted spike, and another detection.

    The clip of a detection at ``t`` spans samples ``s - CLIP_BEFORE .. s + CLIP_AFTER - 1``, i.e. times
    ``[t - 14/fs, t + 13/fs]``. A planted spike inside it is the detection's own when it is the nearest planted
    spike and within 0.5 ms; every other planted spike inside counts as another.

    Parameters
    ----------
    clip_times : dict
        Sort group to the sorted times (s) of the clips in ``cache_thr60.npz``.
    planted : ndarray
        Sorted planted spike times (s), all units pooled.
    fs : float
        Sampling rate (Hz).
    """
    lo, hi = -CLIP_BEFORE / fs, (CLIP_AFTER - 1) / fs
    n_clips = other_planted = other_detection = 0
    for t in clip_times.values():
        t = np.sort(t)
        n_in = _count_within(planted, t, lo, hi)
        j = np.clip(np.searchsorted(planted, t), 1, len(planted) - 1)
        nearest = np.minimum(np.abs(planted[j] - t), np.abs(planted[j - 1] - t))
        own = nearest <= TOL_S  # the own spike lies inside the clip window since TOL_S < 14/fs
        other_planted += int(np.sum(n_in - own.astype(int) > 0))
        other_detection += int(np.sum(_count_within(t, t, lo, hi) - 1 > 0))
        n_clips += len(t)
    return {
        "n_clips": n_clips,
        "window_samples": [-CLIP_BEFORE, CLIP_AFTER - 1],
        "window_ms": [lo * 1e3, hi * 1e3],
        "fraction_with_other_planted_spike": other_planted / n_clips if n_clips else None,
        "fraction_with_other_detection_same_stream": other_detection / n_clips if n_clips else None,
    }


def build_report(run_dir: Path) -> dict[str, Any]:
    """Every check for the extraction in ``run_dir``; see the module docstring."""
    run_dir = Path(run_dir)
    spec = yaml.safe_load((run_dir / "spec.yaml").read_text())
    nwb = Path(spec["recording"]["raw_nwb"])
    manifest_path = nwb.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    resolved = json.loads((run_dir / "resolved.json").read_text())
    fs = float(resolved["groups"][0]["fs"])
    t_pos = np.load(run_dir / "position.npz")["time"]
    window = (float(t_pos[0]), float(t_pos[-1]))

    with h5py.File(nwb, "r") as f:
        unit_ids = f["units/id"][:]
        flat = f["units/spike_times"][:]
    planted = np.sort(flat)

    compare = json.loads((run_dir / "compare_sorted.json").read_text())["units"]
    match = json.loads((run_dir / "unit_match_by_channel.json").read_text())["units"]
    manifest_units = {int(u["unit_id"]): u for u in manifest["units"]}
    table = unit_table(match, compare, manifest_units, unit_ids)
    target_amp = {
        row: manifest_units[int(unit_id)]["amp_uv"] for row, unit_id in enumerate(unit_ids)
    }

    det = {}
    for path in sorted((run_dir / "work").glob("sg*_det.npz")):
        time, channel, _ = load_stream(path)
        det[int(path.stem[2:].split("_")[0])] = (time, channel)
    y_range = tuple(manifest["config"]["y_range_um"])
    real_work = Path(manifest["config"]["inputs"]["extraction_work_dir"])
    with np.load(run_dir / "cache_thr60.npz") as z:
        clips = {int(sg): z[f"times_{i}"] for i, sg in enumerate(z["sort_groups"])}

    def check(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        return {"n": len(rows), "n_ok": int(sum(r[key] for r in rows))}

    return {
        "run_dir": str(run_dir),
        "targets": {
            "recall_units_ge_uv": BIG_UNIT_UV,
            "recall_min": 0.95,
            "depth_tol_um": DEPTH_TOL_UM,
            "amp_relative_tol": AMP_TOL,
            "noise_relative_tol": NOISE_TOL,
        },
        "recall": {
            "compare_sorted_found_low": recall_summary(compare, "found_low", target_amp),
            "unit_match_found_thr60": recall_summary(match, "found_thr60", target_amp),
        },
        "units": table,
        "unit_checks": {"depth": check(table, "depth_ok"), "amplitude": check(table, "amp_ok")},
        "noise": noise_check(
            run_dir / "work", manifest["noise"]["calibration"]["target_per_channel_sd_uv"]
        ),
        "double_detections": double_detections(det, planted, window),
        "detection_multiplicity": {
            "simulated": detection_multiplicity(run_dir / "work", window, y_range),
            "real": detection_multiplicity(real_work, window, y_range),
        },
        "clip_overlap": clip_overlap(clips, planted, fs),
        "provenance": run_provenance(
            seeds={},
            extra={
                "manifest": file_digest(manifest_path),
                "nwb": str(nwb),
                "nwb_size_bytes": nwb.stat().st_size,
                "compare_sorted": file_digest(run_dir / "compare_sorted.json"),
                "unit_match_by_channel": file_digest(run_dir / "unit_match_by_channel.json"),
            },
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    report = build_report(args.run_dir)
    (args.run_dir / "truth.json").write_text(json.dumps(report, indent=1, default=str))
    r = report["recall"]["compare_sorted_found_low"]
    print(
        f"recall (compare_sorted, 60 uV): all {r['all_units']['recall']:.3f}; "
        f">=100 uV {r[f'units_ge_{BIG_UNIT_UV:g}_uv']['recall']:.3f}",
        file=sys.stdout,
    )
    print(
        "same-channel double detections (isolated):",
        report["double_detections"]["same_channel_isolated"],
        "| clip overlap:",
        report["clip_overlap"]["fraction_with_other_planted_spike"],
    )


if __name__ == "__main__":
    main()
