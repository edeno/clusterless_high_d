"""Decode one fold of a loop recording and write its errors as JSON.

usage: python scripts/decode_loop.py DATASET FOLD CANDIDATE OUT.json [--features FILE.npz]

The settings used on the polymer probes, about one shank of 32 contacts per electrode:
  probe:64:nogeom:full:none:100@noise_covariances=measured,log_rate_smoothness_length=10.0
"""

import argparse
import json
from pathlib import Path

from clusterless_high_d.comparison.candidates import parse_candidate
from clusterless_high_d.comparison.data import HeldOutSplit, load_recording
from clusterless_high_d.comparison.loop import score_loop_fold
from clusterless_high_d.comparison.provenance import algorithm_seeds, run_provenance

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("dataset")
parser.add_argument("fold", type=int)
parser.add_argument("candidate")
parser.add_argument("out")
parser.add_argument("--features")
parser.add_argument("--registry", default="configs/comparison_datasets.yaml")
args = parser.parse_args()

overrides = {"features": args.features} if args.features else {}
recording = load_recording(args.dataset, args.registry, fold=args.fold, **overrides)
candidate = parse_candidate(args.candidate)
split = HeldOutSplit.from_recording(recording, args.fold)
result = {
    "dataset": args.dataset,
    "fold": args.fold,
    "candidate": candidate.to_json(),
    "data_fingerprint": recording.fingerprint(),
    "sources": recording.sources,
    **score_loop_fold(candidate, recording, split),
    "provenance": run_provenance(seeds=algorithm_seeds(candidate.algorithm, candidate.params)),
}
Path(args.out).write_text(json.dumps(result, indent=1, default=str))
for name, errors in result["decodes"].items():
    print(name, {k: round(v, 2) for k, v in errors.items()})
