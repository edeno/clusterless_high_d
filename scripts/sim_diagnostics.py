"""Evidence weight, hash share and depth diagnostics of a simulated gio053 session's clusterless fit.

usage: JAX_PLATFORMS=cpu python scripts/sim_diagnostics.py DATASET FOLD CANDIDATE RUN_DIR EXTRACTION_DIR OUT.json
       [--background {none,package}]

DATASET is the whole-shank registry entry (one electrode) of a simulated session, FOLD its
``HeldOutSplit`` fold, CANDIDATE the clusterless probe mixture to fit (on CPU) as ``scripts/decode_loop.py``
does. RUN_DIR holds the simulation's NWB, whose ``units`` table is the planted truth
(``scripts/decode_sim_truth.py`` reads it); EXTRACTION_DIR its extraction, with
``unit_match_by_channel.json``. Writes OUT.json:

``evidence_formula`` the identity evidence scored. ``--background none`` (default) is the real-data
                     originals' ``log f(m, x) - log Lambda(x)``, the one the reproduction tests check;
                     ``package`` is the package likelihood's ``log[f + beta q(m)] - log[Lambda + eps]``.
``evidence_check``   the package-formula evidence summed per bin plus the count term against the package's
                     likelihood of the held-out run (largest per-bin deviation from a constant).
``dependence``       :func:`comparison.evidence_weight.dependence_table` of held-out running spikes, seed 0.
``truth_labels``     shares of detections that are a planted spike's own detection (within 0.5 ms and
                     ``mearec_sim.truth.TRUTH_RADIUS_UM`` of the unit's peak contact,
                     :func:`mearec_sim.truth.pair_detections_to_planted`; every planted unit of the NWB, sorted
                     and unsorted), of those the unsorted units', second detections of a planted spike, and
                     detections with no planted spike in reach.
``hash``             per label, the information table of ``public/shank/hash_info.py`` and the hash share:
                     ``truth`` = the own detection of a planted sorted unit's spike, ``matched`` = the real data's rule
                     (:func:`comparison.depth_and_hash.match_to_sorted_units`).
``depth``            decodes with parts of the shank left out (clusterless, and the matched units with true
                     identities fitted with ``sorted_spikes_kde`` on the same training bins), each depth
                     band's share of running spikes and of identity information, and training-lap map
                     agreement of the matched units by depth. Unit depths are the matching's ``peak_y_um``.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from decode_sim_truth import read_session  # noqa: E402
from sim_truth_report import TOL_S  # noqa: E402

from clusterless_high_d.comparison.candidates import parse_candidate  # noqa: E402
from clusterless_high_d.comparison.data import HeldOutSplit, load_recording, on_grid  # noqa: E402
from clusterless_high_d.comparison.depth_and_hash import (  # noqa: E402
    amplitude_depth_groups,
    group_evidence,
    hash_information_share,
    information_by_depth,
    information_rate,
    information_table,
    map_agreement_by_depth,
    match_to_sorted_units,
    near_sorted_detection,
    spike_information_bits,
    training_occupancy,
)
from clusterless_high_d.comparison.evidence_weight import (  # noqa: E402
    dependence_subsets,
    dependence_table,
    identity_evidence,
    lap_index,
    spike_log_intensity,
    total_rate,
)
from clusterless_high_d.comparison.loop import fit_position_classifier  # noqa: E402
from clusterless_high_d.comparison.metrics import env_coordinates  # noqa: E402
from clusterless_high_d.comparison.provenance import algorithm_seeds, run_provenance  # noqa: E402
from clusterless_high_d.mearec_sim.provenance import file_digest  # noqa: E402
from clusterless_high_d.mearec_sim.truth import (  # noqa: E402
    TRUTH_RADIUS_UM,
    pair_detections_to_planted,
    read_planted,
)

RUN_SPEED = 4.0
MIN_UNIT_SPIKES = 50
DEPTH_BANDS_UM = ((0.0, 1000.0), (1000.0, 2200.0), (2200.0, np.inf))
EVIDENCE_FORMULAS = {
    "none": "log f(m, x) - log Lambda(x)",
    "package": "log[f(m, x) + beta q(m)] - log[Lambda(x) + RATE_EPS_HZ]",
}


def evidence_terms(
    log_intensity: np.ndarray,
    log_background: np.ndarray,
    log_rate_maps: np.ndarray,
    background: str,
) -> tuple[np.ndarray, np.ndarray]:
    """``log f(m, x)`` and ``Lambda(x)`` of the chosen evidence formula.

    Parameters
    ----------
    log_intensity : ndarray, shape (n_spikes, n_bins)
        The mixture's mark intensity, without background.
    log_background : ndarray, shape (n_spikes,)
        The package's ``log beta q(m)``.
    log_rate_maps : ndarray, shape (n_components, n_bins)
    background : {"none", "package"}
    """
    if background == "none":
        return log_intensity, total_rate(log_rate_maps)
    from non_local_detector.likelihoods.common import RATE_EPS_HZ

    return (
        np.logaddexp(log_intensity, log_background[:, None]),
        total_rate(log_rate_maps) + RATE_EPS_HZ,
    )


def matched_unit_spikes(
    units: list[np.ndarray], matched_units: list[dict], extraction_dir: Path
) -> list[np.ndarray]:
    """Spike times of each ``unit_match_by_channel.json`` row, moved to its detected trough.

    Parameters
    ----------
    units : list of ndarray, each shape (n_spikes_u,)
        Spike times (s) by row of the NWB units table.
    matched_units : list of dict
        Rows with ``unit`` (units-table row) and ``trough_lag_samples``.
    extraction_dir : Path
        Holds ``resolved.json``, whose sampling rate the lags are counted in.

    Returns
    -------
    list of ndarray
        One per row of ``matched_units``.
    """
    fs = float(json.loads((extraction_dir / "resolved.json").read_text())["groups"][0]["fs"])
    return [units[r["unit"]] + r["trough_lag_samples"] / fs for r in matched_units]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset")
    parser.add_argument("fold", type=int)
    parser.add_argument("candidate")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("extraction_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--registry", default="configs/comparison_datasets.yaml")
    parser.add_argument("--background", choices=tuple(EVIDENCE_FORMULAS), default="none")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    import jax
    import non_local_detector as nld
    from non_local_detector.likelihoods.common import LOG_RATE_EPS_HZ
    from non_local_detector.likelihoods.mark_reference import background_log_intensity
    from non_local_detector.time_edges import time_edges_from_centers

    assert jax.default_backend() == "cpu", jax.default_backend()
    started = time.perf_counter()

    recording = load_recording(args.dataset, args.registry)
    if recording.n_electrodes != 1:
        raise ValueError(f"{args.dataset} has {recording.n_electrodes} electrodes, not one shank")
    split = HeldOutSplit.from_recording(recording, args.fold)
    if len(split.runs) != 1 or not split.is_held[split.runs[0]].all():
        raise ValueError(f"{args.dataset} fold {args.fold} is not one gap-free run")
    (run,) = split.runs
    candidate = parse_candidate(args.candidate)
    classifier = fit_position_classifier(candidate, recording, split, RUN_SPEED)
    fit_seconds = time.perf_counter() - started
    ((_, _, loop_length),) = recording.environment["track_graph"].edges(data="distance")
    (encoding,) = classifier.encoding_model_.values()
    mixture = encoding["mark_mixtures"][0]
    log_rate_maps = np.asarray(encoding["log_rate_maps"][0], float).T  # (K, n_bins)
    env = classifier.environments_[0]
    centers = np.asarray(env.place_bin_centers_)[:, 0]
    n_bins = centers.size

    # the held-out run on the decode grid
    edges = time_edges_from_centers(recording.time[run])
    start, stop = edges[0], edges[-1]
    animal = env_coordinates(env, recording.position[run])[:, 0]
    running = recording.speed[run] > RUN_SPEED
    bin_position = np.abs(np.subtract.outer(animal, centers)).argmin(1)
    running_seconds = running.sum() * recording.bin_seconds

    # spikes, their peak contact depth and amplitude (the cache's peak channel)
    registry_cache = Path(next(iter(recording.sources)))
    cache = np.load(registry_cache)
    t_all = cache["times_0"]
    kept = on_grid(t_all, recording.time, recording.bin_seconds)
    t = recording.spike_times[0]
    np.testing.assert_array_equal(t, t_all[kept])
    marks = recording.marks[0]
    channel = cache["channel_0"][kept]
    depth = cache["contact_locations_0"][:, 1][channel]
    amplitude = -marks[np.arange(len(t)), channel]
    held = (t >= start) & (t < stop)
    spike_bin = np.searchsorted(edges, t[held], "right") - 1
    running_spike = running[spike_bin]

    # identity evidence of every held-out spike under the chosen formula; the package formula's is
    # checked against the package's likelihood
    log_background = background_log_intensity(
        classifier.mark_reference_[0], marks[held], LOG_RATE_EPS_HZ
    )
    log_mixture, component = spike_log_intensity(mixture, log_rate_maps, marks[held])
    package_f, package_total = evidence_terms(log_mixture, log_background, log_rate_maps, "package")
    package = np.asarray(
        classifier.compute_log_likelihood(None, None, [t[held]], [marks[held]], time_edges=edges),
        float,
    )[:, :n_bins]
    ours = np.zeros((len(run), n_bins))
    np.add.at(ours, spike_bin, package_f - np.log(package_total))
    count = np.bincount(spike_bin, minlength=len(run))
    ours += np.outer(count, np.log(package_total)) - package_total * recording.bin_seconds
    deviation = ours - package
    deviation -= deviation.mean(axis=1, keepdims=True)
    log_f, total = evidence_terms(log_mixture, log_background, log_rate_maps, args.background)
    identity = identity_evidence(log_f, total)

    # labels; the real data's rule takes units with spikes strictly inside the decode grid's span
    units, _, _, _, _, _, truth_inputs = read_session(args.run_dir)
    half = recording.bin_seconds / 2
    window = (recording.time[0] - half, recording.time[-1] + half)
    planted = read_planted(Path(truth_inputs["nwb_path"]))
    claimed_by, in_reach = pair_detections_to_planted(
        t, depth, planted.time, planted.depth_um, TOL_S
    )
    paired = claimed_by >= 0
    is_truth = paired & planted.is_sorted[claimed_by]
    truth_labels = {
        "tolerance_s": TOL_S,
        "radius_um": TRUTH_RADIUS_UM,
        "n_planted_units": {
            "sorted": int((planted.unit_kind == "sorted").sum()),
            "unsorted": int((planted.unit_kind == "unsorted").sum()),
        },
        "paired": float(paired.mean()),
        "paired_with_unsorted_unit": float((paired & ~is_truth).mean()),
        "second_detection": float((in_reach & ~paired).mean()),
        "no_planted_spike": float((~in_reach).mean()),
    }
    match_file = args.extraction_dir / "unit_match_by_channel.json"
    matched_units = json.loads(match_file.read_text())["units"]
    matched = match_to_sorted_units(
        t,
        depth,
        matched_unit_spikes(units, matched_units, args.extraction_dir),
        [r["peak_y_um"] for r in matched_units],
        [r["unit"] for r in matched_units],
        window,
    )
    labels = {"truth": is_truth, "matched": matched >= 0}

    # per-spike information
    occupancy = training_occupancy(
        cache["time"], cache["xy"][:, 0], cache["speed"], (start, stop), centers
    )
    bits = spike_information_bits(log_f, total, bin_position[spike_bin], occupancy)
    held_t, held_amp, held_depth = t[held], amplitude[held], depth[held]
    hash_out = {}
    for name, is_sorted in labels.items():
        near = near_sorted_detection(t, depth, is_sorted)[held]
        share = hash_information_share(
            bits, is_sorted[held], running_spike, held_t, running_seconds
        )
        hash_out[name] = {
            "sorted_fraction_all_spikes": float(is_sorted.mean()),
            "hash_share": float(share["hash_share"]),
            "table": {
                name: dict(
                    zip(("bits_per_spike", "se", "bits_per_s", "spikes_per_s"), row, strict=True)
                )
                for name, row in information_table(
                    bits, is_sorted[held], near, held_amp, running_spike, held_t, running_seconds
                ).items()
            },
        }

    # dependence
    r = running_spike
    rows = dependence_table(
        identity[r],
        spike_bin[r],
        running,
        bin_position,
        lap_index(animal),
        component[r],
        log_rate_maps,
        subsets=dependence_subsets(held_amp[r], held_depth[r]),
        bin_seconds=recording.bin_seconds,
    )
    dependence = {
        name: {f"{w:g}": {"weight": b, "bits": i} for w, (b, i) in row.items()}
        for name, row in rows.items()
    }

    # depth, from the matched units as the real data has them
    unit_index = [r["unit"] for r in matched_units]
    unit_depth = np.array([r["peak_y_um"] for r in matched_units], float)
    on_session = [s[on_grid(s, recording.time, recording.bin_seconds)] for s in units]
    keep = [j for j, i in enumerate(unit_index) if len(on_session[i]) >= MIN_UNIT_SPIKES]
    keep_units = [unit_index[j] for j in keep]
    sorted_model = nld.ContFragSortedSpikesClassifier(
        environments=recording.make_environment(),
        sorted_spikes_algorithm="sorted_spikes_kde",
        sampling_frequency=recording.sampling_frequency,
    )
    sorted_model.fit(
        position_time=recording.time,
        position=recording.position,
        spike_times=[on_session[i] for i in keep_units],
        is_training=split.is_training & (recording.speed > RUN_SPEED),
    )
    sorted_encoding = sorted_model.encoding_model_
    if "place_fields" not in sorted_encoding:
        (sorted_encoding,) = sorted_encoding.values()
    unit_counts = np.stack([np.histogram(units[i], edges)[0] for i in keep_units])
    states = np.asarray(sorted_model.state_ind_)
    transition = (
        np.asarray(sorted_model.continuous_state_transitions_)
        * np.asarray(sorted_model.discrete_state_transitions_)[np.ix_(states, states)]
    )
    initial = np.asarray(sorted_model.initial_conditions_)
    groups = amplitude_depth_groups(held_amp, held_depth)
    evidence, _ = group_evidence(identity, spike_bin, groups, 12, len(run))
    decodes = information_by_depth(
        evidence,
        np.asarray(sorted_encoding["place_fields"]),
        unit_counts,
        unit_depth[keep],
        transition,
        initial / initial.sum(),
        centers,
        animal,
        running,
        loop_length,
        bin_seconds=recording.bin_seconds,
    )
    all_info = information_rate(bits, running_spike, held_t, running_seconds)
    bands = []
    for low, high in DEPTH_BANDS_UM:
        band = running_spike & (held_depth >= low) & (held_depth < high)
        rate = information_rate(bits, band, held_t, running_seconds)
        bands.append(
            {
                "low_um": low,
                "high_um": None if np.isinf(high) else high,
                "spike_share": float(band.sum() / running_spike.sum()),
                "information_share": float(rate[2] / all_info[2]),
            }
        )
    maps = map_agreement_by_depth(
        cache["time"],
        cache["xy"][:, 0],
        cache["speed"],
        (recording.time[run[0]], recording.time[run[-1]]),
        [units[i] for i in unit_index],
        unit_depth,
        loop_length=loop_length,
    )

    out = {
        "dataset": args.dataset,
        "fold": args.fold,
        "candidate": candidate.to_json(),
        "data_fingerprint": recording.fingerprint(),
        "sources": recording.sources,
        "truth_inputs": truth_inputs | {"unit_match_by_channel": file_digest(match_file)},
        "n_held_spikes": int(held.sum()),
        "n_running_spikes": int(running_spike.sum()),
        "running_seconds": float(running_seconds),
        "n_laps_held": int(lap_index(animal).max() + 1),
        "evidence_formula": EVIDENCE_FORMULAS[args.background],
        "evidence_check": {"max_abs_deviation_nats": float(np.abs(deviation).max())},
        "truth_labels": truth_labels,
        "dependence": dependence,
        "hash": hash_out,
        "depth": {
            "decodes": decodes,
            "bands": bands,
            "map_agreement": maps,
            "n_sorted_units": len(keep_units),
        },
        "fit_seconds": fit_seconds,
        "total_seconds": time.perf_counter() - started,
        "provenance": run_provenance(
            seeds={
                "dependence_shuffles": 0,
                **algorithm_seeds(candidate.algorithm, candidate.params),
            }
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=str))
    print(
        "evidence check, largest deviation (nats):", out["evidence_check"]["max_abs_deviation_nats"]
    )
    for name in ("real", "independent", "blocks", "by_lap", "model"):
        print(f"{name:12s}", {w: round(v["weight"], 2) for w, v in dependence[name].items()})
    print("truth labels:", truth_labels)
    for name, h in hash_out.items():
        print(f"hash share ({name}): {h['hash_share']:.3f}")
    print(
        "bottom 1 mm:",
        bands[0],
        "| all",
        decodes["all"],
        "| leave out bottom",
        decodes["leave out bottom"],
    )


if __name__ == "__main__":
    main()
