"""Same-channel detection pairs within 0.5 ms: real against simulated, and which templates cause them.

usage: python scripts/sim_duplicate_report.py RUN_DIR

RUN_DIR is the simulated extraction folder that ``sim_truth_report.py`` has already run on. Adds
``same_channel_duplicates`` to ``RUN_DIR/truth.json``. Real same-channel pairs also include two different neurons
firing within 0.5 ms, so the real rate is an upper bound on the detector's own doubles:

``rates``       for the simulated and the real session (same code, window and depth range as
                ``detection_multiplicity``): detections kept, same-channel pairs (consecutive detections on one
                peak channel of one stream within 0.5 ms), pairs per 1,000 detections, the gap distribution in
                0.1 ms bins, and the median ratio of the second to the first peak's absolute amplitude.
``attribution`` the isolated planted spikes (no other planted spike within 1 ms) that have a same-channel pair
                within 0.5 ms on a stream, grouped by planted unit and by ``match.template_index``: share of the
                duplicates of the top templates, duplicates per isolated spike for each template.
``templates``   the worst templates' derived waveform on its peak channel after the extraction's band-pass
                (5th-order Butterworth, ``sosfiltfilt``): trough, and the most negative value 0.13-0.40 ms after it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml
from scipy.signal import butter, sosfiltfilt

TOL_S = 0.5e-3
ISOLATION_S = 1e-3
GAP_EDGES_MS = np.arange(0.0, 0.6, 0.1)


def same_channel_pairs(
    time: np.ndarray, channel: np.ndarray, amp: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Consecutive detections on one channel within 0.5 ms.

    Parameters
    ----------
    time, channel, amp : ndarray, shape (n_detections,)
        Detection times (s), peak channel ids and peak amplitudes (uV).

    Returns
    -------
    first, second : ndarray
        Indices into the inputs of the earlier and later detection of each pair.
    gap_ms, ratio : ndarray, shape (n_pairs,)
        Gap (ms) and ``|amp[second]| / |amp[first]|``.
    """
    order = np.lexsort((time, channel))
    t, c = time[order], channel[order]
    close = (c[1:] == c[:-1]) & (t[1:] - t[:-1] <= TOL_S)
    first, second = order[:-1][close], order[1:][close]
    return (
        first,
        second,
        (time[second] - time[first]) * 1e3,
        np.abs(amp[second]) / np.abs(amp[first]),
    )


def _stream_arrays(path: Path, window: tuple[float, float], y_range: tuple[float, float]):
    with np.load(path) as z:
        t = z["time"]
        pc = z["peak_channel"]
        y = z["all_channel_locations"][pc, 1]
        keep = (t >= window[0]) & (t <= window[1]) & (y >= y_range[0]) & (y < y_range[1])
        return t[keep], z["all_channel_ids"][pc][keep], z["peak_amp"][keep]


def rates(
    work_dir: Path, window: tuple[float, float], y_range: tuple[float, float]
) -> dict[str, Any]:
    """Pairs per 1,000 detections, gap histogram and amplitude ratio over the streams of ``work_dir``."""
    n_det = 0
    gaps, ratios = [], []
    per_stream = {}
    for path in sorted(Path(work_dir).glob("sg*_det.npz")):
        t, c, a = _stream_arrays(path, window, y_range)
        if len(t) == 0:
            continue
        _, _, gap, ratio = same_channel_pairs(t, c, a)
        per_stream[path.stem.split("_")[0]] = {
            "n_detections": int(len(t)),
            "pairs": int(len(gap)),
            "pairs_per_1000": 1000.0 * len(gap) / len(t),
        }
        n_det += len(t)
        gaps.append(gap)
        ratios.append(ratio)
    gap, ratio = np.concatenate(gaps), np.concatenate(ratios)
    return {
        "n_detections": n_det,
        "pairs": int(len(gap)),
        "pairs_per_1000_detections": 1000.0 * len(gap) / n_det,
        "gap_hist_ms": {
            f"{lo:.1f}-{hi:.1f}": int(np.sum((gap >= lo) & (gap < hi)))
            for lo, hi in zip(GAP_EDGES_MS[:-1], GAP_EDGES_MS[1:], strict=True)
        },
        "gap_ms_percentiles_0_50_100": np.percentile(gap, [0, 50, 100]).tolist()
        if len(gap)
        else None,
        "median_second_to_first_amplitude": float(np.median(ratio)) if len(ratio) else None,
        "per_stream": per_stream,
    }


def attribute(
    run_dir: Path,
    planted: np.ndarray,
    planted_unit: np.ndarray,
    window: tuple[float, float],
    y_range: tuple[float, float],
    template_of_unit: dict[int, int],
) -> dict[str, Any]:
    """Isolated planted spikes with a same-channel pair within 0.5 ms, by unit and by template."""
    order = np.argsort(planted)
    planted, planted_unit = planted[order], planted_unit[order]
    inside = (planted >= window[0]) & (planted <= window[1])
    n_near = np.searchsorted(planted, planted + ISOLATION_S, "right") - np.searchsorted(
        planted, planted - ISOLATION_S, "left"
    )
    isolated = inside & (n_near == 1)
    spikes = np.flatnonzero(isolated)
    dup = np.zeros(len(planted), bool)
    for path in sorted((run_dir / "work").glob("sg*_det.npz")):
        t, c, a = _stream_arrays(path, (-np.inf, np.inf), (-np.inf, np.inf))
        order_t = np.argsort(t, kind="stable")
        t, c = t[order_t], c[order_t]
        lo = np.searchsorted(t, planted[spikes] - TOL_S, "left")
        hi = np.searchsorted(t, planted[spikes] + TOL_S, "right")
        for k in np.flatnonzero(hi - lo >= 2):
            ch = c[lo[k] : hi[k]]
            if len(np.unique(ch)) < len(ch):
                dup[spikes[k]] = True
    units = np.unique(planted_unit)
    by_unit = {
        int(u): (
            int(np.sum(dup & (planted_unit == u))),
            int(np.sum(isolated & (planted_unit == u))),
        )
        for u in units
    }
    by_template: dict[int, list[int]] = {}
    for u, (d, n) in by_unit.items():
        row = by_template.setdefault(template_of_unit[u], [0, 0, 0])
        row[0] += d
        row[1] += n
        row[2] += 1
    total = int(dup.sum())
    templates = sorted(by_template.items(), key=lambda kv: -kv[1][0])
    return {
        "isolated_planted_spikes": int(isolated.sum()),
        "isolated_duplicates": total,
        "units_with_duplicates": int(sum(d > 0 for d, _ in by_unit.values())),
        "n_templates": len(by_template),
        "top_units": [
            {"unit_id": u, "duplicates": d, "isolated_spikes": n, "per_spike": d / n if n else None}
            for u, (d, n) in sorted(by_unit.items(), key=lambda kv: -kv[1][0])[:10]
        ],
        "top_templates": [
            {
                "template_index": ti,
                "duplicates": d,
                "isolated_spikes": n,
                "n_units": nu,
                "per_spike": d / n if n else None,
                "share_of_duplicates": d / total if total else None,
            }
            for ti, (d, n, nu) in templates[:10]
        ],
        "top_1_2_5_10_share": [
            sum(d for _, (d, _, _) in templates[:k]) / total if total else None
            for k in (1, 2, 5, 10)
        ],
        "template_per_spike_all": {str(ti): d / n if n else None for ti, (d, n, _) in templates},
    }


def template_lobes(
    templates: np.ndarray, rows: list[int], fs: float, bandpass=(300, 6000)
) -> list[dict]:
    """Band-passed waveform on each row's peak channel: trough and the second negative lobe after it.

    ``templates`` is ``(n_templates, n_channels, n_samples)`` (uV, ``fs`` Hz). The waveform is zero-padded
    by its length on each side before ``sosfiltfilt`` (5th-order Butterworth, as the extraction).
    """
    sos = butter(5, bandpass, btype="bandpass", fs=fs, output="sos")
    out = []
    for r in rows:
        peak_ch = int(np.argmin(templates[r].min(axis=1)))
        w = templates[r, peak_ch].astype(float)
        n = len(w)
        f = sosfiltfilt(sos, np.r_[np.zeros(n), w, np.zeros(n)])[n : 2 * n]
        trough = int(np.argmin(f))
        lo, hi = trough + int(np.ceil(0.13e-3 * fs)), trough + int(np.floor(0.40e-3 * fs))
        seg = f[lo : hi + 1]
        # local minima (strictly below both neighbours) inside the window
        inner = np.flatnonzero((seg[1:-1] < seg[:-2]) & (seg[1:-1] < seg[2:])) + 1
        out.append(
            {
                "template_row": r,
                "peak_channel": peak_ch,
                "raw_trough_uv": float(w.min()),
                "filtered_trough_uv": float(f[trough]),
                "filtered_min_0.13_to_0.40_ms_after_uv": float(seg.min()),
                "ratio_of_that_min_to_trough": float(seg.min() / f[trough]),
                "local_minima_in_window": [
                    {"ms_after_trough": float((lo + i - trough) / fs * 1e3), "uv": float(seg[i])}
                    for i in inner
                ],
                "filtered_waveform_uv_from_trough_minus_1ms_to_plus_1ms": f[
                    max(trough - int(1e-3 * fs), 0) : trough + int(1e-3 * fs) + 1
                ]
                .round(2)
                .tolist(),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir
    truth = json.loads((run_dir / "truth.json").read_text())
    spec = yaml.safe_load((run_dir / "spec.yaml").read_text())
    nwb = Path(spec["recording"]["raw_nwb"])
    manifest = json.loads((nwb.parent / "manifest.json").read_text())
    t_pos = np.load(run_dir / "position.npz")["time"]
    window = (float(t_pos[0]), float(t_pos[-1]))
    y_range = tuple(manifest["config"]["y_range_um"])
    real_work = Path(manifest["config"]["inputs"]["extraction_work_dir"])

    with h5py.File(nwb, "r") as f:
        ids = f["units/id"][:]
        flat = f["units/spike_times"][:]
        stop = f["units/spike_times_index"][:].astype(int)
    unit_of_spike = np.repeat(ids, np.diff(np.r_[0, stop]))
    manifest_units = list(manifest["units"])
    manifest_row = {int(u["unit_id"]): k for k, u in enumerate(manifest_units)}
    template_of_unit = {
        int(u): int(manifest_units[manifest_row[int(u)]]["match"]["template_index"]) for u in ids
    }

    result: dict[str, Any] = {
        "definition": "same-channel pair = consecutive detections on one peak channel of one stream within 0.5 ms",
        "note": (
            "A measurement, not a check: the detector makes every local peak a detection and the real recording has "
            "same-channel pairs. Real pairs also include two different neurons firing within 0.5 ms (the real "
            "second-to-first amplitude ratio, above that of the sim, shows it), so the real rate is an upper bound "
            "on the detector's own doubles."
        ),
        "rates": {
            "simulated": rates(run_dir / "work", window, y_range),
            "real": rates(real_work, window, y_range),
        },
        "attribution": attribute(run_dir, flat, unit_of_spike, window, y_range, template_of_unit),
    }
    derived = Path(manifest["outputs"]["derived_templates"])
    with h5py.File(derived, "r") as f:
        templates = f["templates"][:]
    fs = float(manifest["fs"])
    worst = result["attribution"]["top_templates"][:2]
    # the derived library's row k is manifest unit k (checked below), so a template_index's derived row is
    # the row of one unit that uses it
    row_of_template = {}
    for k, u in enumerate(manifest_units):
        row_of_template.setdefault(int(u["match"]["template_index"]), k)
    rows = [row_of_template[w["template_index"]] for w in worst]
    with h5py.File(derived, "r") as f:
        electrode_y = f["info/electrodes/pos"][:, 1]
    peak_y = electrode_y[np.argmin(templates.min(axis=2), axis=1)]
    result["derived_row_matches_manifest_unit_depth"] = {
        "n_rows": len(peak_y),
        "n_equal": int(
            np.sum(np.isclose(peak_y, [u["derived_peak_y_um"] for u in manifest_units]))
        ),
    }
    result["templates"] = template_lobes(templates, rows, fs)
    for w, r in zip(worst, result["templates"], strict=True):
        r["template_index"] = w["template_index"]
    truth["same_channel_duplicates"] = result
    (run_dir / "truth.json").write_text(json.dumps(truth, indent=1, default=str))
    s, r = result["rates"]["simulated"], result["rates"]["real"]
    print(
        f"pairs per 1000 detections: simulated {s['pairs_per_1000_detections']:.2f}, real {r['pairs_per_1000_detections']:.2f}"
    )
    print("top template shares (1, 2, 5, 10):", result["attribution"]["top_1_2_5_10_share"])


if __name__ == "__main__":
    main()
