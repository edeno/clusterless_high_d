"""Score fitted harness runs by how well each predicts electrodes it did not see.

usage: python scripts/score_held_out_electrodes.py OUT.json --judge RUN_DIR --decoders RUN_DIR [RUN_DIR ...]

Runs must have been made with ``save_model: true`` and share one fold. Repeat with a
second kind of judge: the ranking can depend on it.
"""

import argparse
import json
from pathlib import Path

import non_local_detector

from clusterless_high_d.comparison.held_out_electrodes import score_runs
from clusterless_high_d.comparison.provenance import package_provenance

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("out")
parser.add_argument("--judge", required=True)
parser.add_argument("--decoders", required=True, nargs="+")
parser.add_argument("--rate-dataset", help="dataset whose spikes measure the shared rate")
parser.add_argument("--exclude", type=int, nargs="*", default=[], help="electrode ids to leave out")
args = parser.parse_args()

result = score_runs(args.judge, args.decoders, args.rate_dataset, args.exclude)
result["package"] = package_provenance(non_local_detector)
Path(args.out).write_text(json.dumps(result, indent=1, default=str))
for run, score in result["scores"].items():
    print(run)
    for name in ("identity_running", "rate_adjusted_all"):
        if name in score:
            print("  {}: {per_second:.1f} [{low:.1f}, {high:.1f}]".format(name, **score[name]))
