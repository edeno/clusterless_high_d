"""Simulate one session with MEArec from a YAML config and write it as an NWB file with the real layout.

usage (generation env: Python 3.11, MEArec 1.11.0, spikeinterface 0.99.1; no JAX):
    PYTHONPATH=src python scripts/mearec_generate_session.py CONFIG.yaml [--allow-uncommitted]

The config schema is in ``clusterless_high_d.mearec_sim.generate``. Writes the NWB file under the config's large
folder and config.yaml, fields.npz and manifest.json under its output folder; prints the NWB path. It refuses to
run while ``src/clusterless_high_d/mearec_sim`` has uncommitted changes, unless ``--allow-uncommitted``.
"""

import argparse
from pathlib import Path

from clusterless_high_d.mearec_sim.generate import generate_session


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--allow-uncommitted",
        action="store_true",
        help="run although the simulation package has uncommitted changes (recorded in the manifest)",
    )
    args = parser.parse_args()
    print(generate_session(args.config, allow_uncommitted=args.allow_uncommitted), flush=True)


if __name__ == "__main__":
    main()
