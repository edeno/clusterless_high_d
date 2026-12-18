"""Build a MEArec template library on the Neuropixels 1.0 layout of the real recording, with a manifest.

usage (generation env: Python 3.11, NEURON<9, MEArec 1.11.0, LFPy, MEAutility; no JAX):
    PYTHONPATH=src python scripts/mearec_build_templates.py --probe NAME --n-per-model N --seed S
        --min-amp UV --out DIR [--y-range LO HI] [--models M ...]

--probe        name the NP1.0 probe is registered under for the run (its MEAutility YAML is removed at exit)
--n-per-model  templates generated for each bundled BBP cell model
--min-amp      MEArec ``min_amp``: smallest accepted peak-to-peak amplitude (uV)
--y-range      soma depth range in hardware coordinates (um along the shank; default the whole probe)
--models       cell models to use (default all bundled)

NEURON cannot load a second compiled model library in one process, so each cell model runs in its own
subprocess (seed ``S + model index``), compiled from a fresh copy of its folder under DIR/models/MODEL/scratch.
Writes DIR/templates.h5 (all models merged) and DIR/manifest.json with the arguments, versions, probe offset
and each model's wall time, templates made and peak memory.
"""

import argparse
import hashlib
import importlib.metadata
import json
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from clusterless_high_d.mearec_sim.probe import (
    mearec_offset,
    mearec_to_hardware_order,
    np1_hardware_locations,
    register_np1_probe,
)

EXTRACTION_HELPERS = Path("/cumulus/edeno/lowocc/benchmark/public/extract/raw_nwb.py")
PACKAGES = ("MEArec", "NEURON", "MEAutility", "LFPy", "numpy", "scipy")
PER_MODEL_FIELDS = ("seed", "n_templates", "wall_s", "wall_s_per_template", "peak_rss_mb")


def peak_rss_mb() -> float:
    """Peak resident memory of this process, MB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux reports kB


def file_digest(path: Path) -> str:
    """SHA-256 of one file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_digest(folder: Path) -> str:
    """SHA-256 over the relative paths and contents of every file under ``folder``, in sorted order."""
    h = hashlib.sha256()
    for f in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        h.update(str(f.relative_to(folder)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def package_versions() -> dict[str, str]:
    """Installed versions of the packages the library depends on, plus Python."""
    versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    versions["python"] = sys.version.split()[0]
    return versions


def git_state() -> dict[str, object]:
    """Commit of the repository holding this script, and whether tracked files have uncommitted changes."""
    cwd = Path(__file__).resolve().parent
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {"commit": commit, "uncommitted_changes": bool(status.strip())}


def build_one_model(args: argparse.Namespace, model: str) -> None:
    """Generate ``args.n_per_model`` templates of one cell model into ``args.out`` (templates.h5, manifest.json)."""
    import MEArec
    import MEAutility

    hardware = np1_hardware_locations()
    y_lo, y_hi = args.y_range if args.y_range else (hardware[:, 1].min(), hardware[:, 1].max())
    scratch = (
        args.out / "scratch"
    )  # NEURON compiles and MEArec stages templates here, not in /tmp or $HOME
    scratch.mkdir(parents=True, exist_ok=True)
    probe_yaml = register_np1_probe(args.probe)
    work = tempfile.mkdtemp(prefix="np1_cells_", dir=scratch)
    try:
        positions = MEAutility.return_mea(args.probe).positions
        if not np.array_equal(mearec_to_hardware_order(positions), np.arange(len(positions))):
            raise RuntimeError("registered probe is not in hardware-channel order")
        offset_y, offset_x = mearec_offset(positions)

        params = MEArec.get_default_templates_params()
        params.update(probe=args.probe, n=args.n_per_model, min_amp=args.min_amp, seed=args.seed)
        params["ylim"] = [float(y_lo + offset_y), float(y_hi + offset_y)]

        shutil.copytree(
            Path(MEArec.__file__).parent / "cell_models" / "bbp" / model, Path(work) / model
        )
        t0 = time.perf_counter()
        tempgen = MEArec.gen_templates(
            cell_models_folder=work,
            params=params,
            templates_tmp_folder=scratch / "templates_tmp",
            parallel=False,
            recompile=True,
            delete_tmp=False,  # MEArec's own removal of its staging folder fails on NFS
            verbose=False,
        )
        wall = time.perf_counter() - t0
        MEArec.save_template_generator(tempgen, args.out / "templates.h5", verbose=False)
        n_made = len(tempgen.templates)
        manifest = {
            "model": model,
            "seed": args.seed,
            "n_templates": n_made,
            "wall_s": wall,
            "wall_s_per_template": wall / max(n_made, 1),
            "peak_rss_mb": peak_rss_mb(),
            "versions": package_versions(),
            "probe_yaml_sha256": file_digest(probe_yaml),
            "cell_model_sha256": tree_digest(
                Path(MEArec.__file__).parent / "cell_models" / "bbp" / model
            ),
            "mearec_offset_um": {"y": float(offset_y), "x": float(offset_x)},
            "soma_ylim_mearec_um": params["ylim"],
        }
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    finally:
        probe_yaml.unlink(missing_ok=True)
        shutil.rmtree(
            scratch, ignore_errors=True
        )  # NEURON keeps its library open; NFS may leave .nfs files


def merge_models(args: argparse.Namespace, models: list[str]):
    """Merge the per-model libraries into DIR/templates.h5; returns its path and the merged generator."""
    import MEArec
    from MEArec.generators.templategenerator import TemplateGenerator

    parts = [
        MEArec.load_templates(args.out / "models" / m / "templates.h5", verbose=False)
        for m in models
    ]
    info = parts[0].info
    info["params"]["n"] = sum(len(p.templates) for p in parts)
    merged = TemplateGenerator(
        temp_dict={
            "templates": np.concatenate([p.templates for p in parts]),
            "locations": np.concatenate([p.locations for p in parts]),
            "rotations": np.concatenate([p.rotations for p in parts]),
            "celltypes": np.concatenate([np.asarray(p.celltypes) for p in parts]),
        },
        info=info,
    )
    library = args.out / "templates.h5"
    MEArec.save_template_generator(merged, library, verbose=False)
    return library, merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--probe", required=True)
    parser.add_argument("--n-per-model", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--min-amp", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--y-range", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        (model,) = args.models
        build_one_model(args, model)
        return

    import MEArec

    bundled = sorted(
        p.name
        for p in (Path(MEArec.__file__).parent / "cell_models" / "bbp").iterdir()
        if p.is_dir()
    )
    if args.models and set(args.models) - set(bundled):
        raise SystemExit(f"unknown cell models: {sorted(set(args.models) - set(bundled))}")
    models = [m for m in bundled if args.models is None or m in args.models]

    t_start = time.perf_counter()
    for i, model in enumerate(models):
        out = args.out / "models" / model
        out.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, __file__, "--worker", "--probe", args.probe]
        command += ["--n-per-model", str(args.n_per_model), "--seed", str(args.seed + i)]
        command += ["--min-amp", str(args.min_amp), "--out", str(out), "--models", model]
        if args.y_range:
            command += ["--y-range", *map(str, args.y_range)]
        subprocess.run(command, check=True)
        done = json.loads((out / "manifest.json").read_text())
        print(
            f"{model}: {done['n_templates']} templates, {done['wall_s']:.1f} s, peak {done['peak_rss_mb']:.0f} MB",
            flush=True,
        )
    total_wall = time.perf_counter() - t_start

    library, merged = merge_models(args, models)
    per_model = {
        m: json.loads((args.out / "models" / m / "manifest.json").read_text()) for m in models
    }
    first = per_model[models[0]]
    n_total = len(merged.templates)
    manifest = {
        "args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "worker"
        },
        "git": git_state(),
        "versions": first["versions"],
        "seeds": {m: v["seed"] for m, v in per_model.items()},
        "input_sha256": {
            "probe_yaml": first["probe_yaml_sha256"],
            "extraction_raw_nwb.py": file_digest(EXTRACTION_HELPERS),
            "cell_models": {m: v["cell_model_sha256"] for m, v in per_model.items()},
        },
        "mearec_offset_um": first["mearec_offset_um"],
        "soma_ylim_mearec_um": first["soma_ylim_mearec_um"],
        "n_templates": n_total,
        "templates_shape": list(merged.templates.shape),
        "total_wall_s": total_wall,
        "wall_s_per_template": total_wall / max(n_total, 1),
        "peak_rss_mb": max(v["peak_rss_mb"] for v in per_model.values()),
        "per_model": {m: {k: v[k] for k in PER_MODEL_FIELDS} for m, v in per_model.items()},
        "library": str(library),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{n_total} templates in {total_wall:.1f} s -> {library}")


if __name__ == "__main__":
    main()
