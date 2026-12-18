"""The simulated NWB file has the real gio053 layout and runs through the real resolver and preprocessing."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from clusterless_high_d.mearec_sim.nwb import write_sim_spec, write_simulated_nwb
from clusterless_high_d.mearec_sim.population import UnitTarget
from clusterless_high_d.mearec_sim.probe import in_brain_channels

EXTRACT = Path("/cumulus/edeno/lowocc/benchmark/public/extract")
LAB_EXTRACT = "/cumulus/edeno/lowocc/benchmark/extract"
REAL_NWB = Path(
    "/cumulus/edeno/lowocc/benchmark/public/dandi_000053/sub-npI3/"
    "sub-npI3_ses-20190421_behavior+ecephys.nwb"
)
REAL_SPEC = EXTRACT / "specs" / "gio053_npI3_20190421_vr.yaml"
TEMPLATE = Path(__file__).parents[2] / "configs" / "sim_specs" / "gio053_npI3_20190421_vr.yaml"
SERIES = "acquisition/ElectricalSeries"
POSITION = "processing/behavior/Position/position"
FS = 30_000.0
N_SAMPLES = int(2 * FS)
WINDOW_S = (100.0, 102.0)  # real session time, inside the first position stretch (0-727.1 s)
Y_RANGE_UM = (1000.0, 1640.0)
BUFFER_SAMPLES = 16_384  # several read_chunk calls for the 2 s file
SESSION = "sim_test"


def _raw_nwb():
    if str(EXTRACT) not in sys.path:
        sys.path.append(str(EXTRACT))
    import raw_nwb

    return raw_nwb


def _units(kind, ids, rng):
    out = []
    for i in ids:
        target = UnitTarget(
            i,
            kind,
            float(rng.uniform(1000, 1640)),
            float(rng.uniform(60, 300)),
            float(rng.uniform(1, 20)),
            float(rng.uniform(0.1, 2)),
        )
        out.append((target, np.sort(rng.uniform(0, N_SAMPLES / FS, rng.integers(0, 40)))))
    return out


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sim_nwb")
    rng = np.random.default_rng(0)
    uv_per_count = _raw_nwb().series_info(str(REAL_NWB), SERIES)["uv_per_count"]
    counts = rng.integers(-512, 512, (N_SAMPLES, 384)).astype(np.int16)
    calls = []

    def read_chunk(start, stop):
        calls.append((start, stop))
        return counts[start:stop]

    sorted_units, unsorted_units = (
        _units("sorted", [3, 7, 11], rng),
        _units("unsorted", [0, 1], rng),
    )
    path = folder / f"{SESSION}.nwb"
    write_simulated_nwb(
        path,
        read_chunk,
        N_SAMPLES,
        fs=FS,
        uv_per_count=uv_per_count,
        real_nwb=REAL_NWB,
        window_s=WINDOW_S,
        sorted_units=sorted_units,
        unsorted_units=unsorted_units,
        buffer_samples=BUFFER_SAMPLES,
    )
    spec = write_sim_spec(TEMPLATE, folder / "spec.yaml", path, SESSION, Y_RANGE_UM)
    return {
        "folder": folder,
        "path": path,
        "spec": spec,
        "counts": counts,
        "calls": calls,
        "uv_per_count": uv_per_count,
        "sorted_units": sorted_units,
        "unsorted_units": unsorted_units,
    }


def test_voltage_electrodes_and_position_copy_the_real_layout(sim):
    raw_nwb = _raw_nwb()
    starts, stops = zip(*sim["calls"], strict=True)
    assert starts[0] == 0 and stops[-1] == N_SAMPLES and list(starts[1:]) == list(stops[:-1])
    assert max(b - a for a, b in sim["calls"]) <= BUFFER_SAMPLES
    with h5py.File(sim["path"], "r") as f:
        data = f[SERIES]["data"]
        assert data.dtype == np.int16
        np.testing.assert_array_equal(data[:], sim["counts"])
        assert data.attrs["conversion"] == sim["uv_per_count"] * 1e-6
    info = raw_nwb.series_info(str(sim["path"]), SERIES)
    assert info == {
        "fs": FS,
        "t_start": 0.0,
        "n_samples": N_SAMPLES,
        "n_channels": 384,
        "uv_per_count": sim["uv_per_count"],
    }

    real_el, sim_el = (
        raw_nwb.read_electrodes(str(REAL_NWB), SERIES),
        raw_nwb.read_electrodes(str(sim["path"]), SERIES),
    )
    assert sorted(sim_el) == sorted(real_el)
    for name in real_el:
        np.testing.assert_array_equal(sim_el[name], real_el[name], err_msg=name)
    np.testing.assert_array_equal(sim_el["shank_electrode_number"], np.arange(384))

    with h5py.File(REAL_NWB, "r") as real, h5py.File(sim["path"], "r") as f:
        t_real = real[POSITION]["timestamps"][:]
        keep = (
            (t_real >= WINDOW_S[0])
            & (t_real <= WINDOW_S[1])
            & (t_real - WINDOW_S[0] <= (N_SAMPLES - 1) / FS)
        )
        np.testing.assert_array_equal(f[POSITION]["timestamps"][:], t_real[keep] - WINDOW_S[0])
        np.testing.assert_array_equal(f[POSITION]["data"][:], real[POSITION]["data"][keep])
        for attr in ("conversion", "unit"):
            assert f[POSITION]["data"].attrs[attr] == real[POSITION]["data"].attrs[attr]


def test_sim_spec_changes_only_paths_session_clock_window_and_depth(sim):
    real, written = (
        yaml.safe_load(REAL_SPEC.read_text()),
        yaml.safe_load(Path(sim["spec"]).read_text()),
    )
    with h5py.File(sim["path"], "r") as f:
        t = f[POSITION]["timestamps"][:]
    assert written["session"] == SESSION and written["nwb_file_name"] == sim["path"].name
    assert written["window"] == [0.0, float(t[-1] - t[0])]
    assert written["recording"]["raw_nwb"] == str(sim["path"]) == written["position"]["nwb"]
    assert written["recording"]["time_offset_s"] == 0
    assert written["recording"]["streams"]["depth_range_um"] == list(Y_RANGE_UM)
    for key in ("session", "nwb_file_name", "window"):
        real.pop(key), written.pop(key)
    for key in ("raw_nwb", "time_offset_s"):
        real["recording"].pop(key), written["recording"].pop(key)
    (
        real["recording"]["streams"].pop("depth_range_um"),
        written["recording"]["streams"].pop("depth_range_um"),
    )
    real["position"].pop("nwb"), written["position"].pop("nwb")
    assert written == real
    with pytest.raises(ValueError, match="depth_block_um"):
        write_sim_spec(TEMPLATE, sim["folder"] / "bad.yaml", sim["path"], SESSION, (1000.0, 1500.0))


def _extraction_python():
    """The interpreter run_public.sh runs the extraction with."""
    match = re.search(r"^PY=(\S+)$", (EXTRACT / "run_public.sh").read_text(), re.MULTILINE)
    return match.group(1)


def test_nwb_passes_resolver(sim):
    raw_nwb = _raw_nwb()
    data_root = sim["folder"] / "data"
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_PLATFORMS": "cpu",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    py = _extraction_python()
    cwd = "/cumulus/edeno/clusterless_high_d"  # as run_public.sh
    subprocess.run(
        [py, str(EXTRACT / "resolve_public.py"), str(sim["spec"]), "--data-root", str(data_root)],
        env={**env, "PYTHONPATH": f"{EXTRACT}:{LAB_EXTRACT}"},
        cwd=cwd,
        check=True,
    )
    session_dir = data_root / SESSION
    subprocess.run(
        [py, str(EXTRACT / "preprocess_raw.py"), str(session_dir), "1"],
        env={**env, "PYTHONPATH": str(EXTRACT)},
        cwd=cwd,
        check=True,
    )

    resolved = json.loads((session_dir / "resolved.json").read_text())
    pp = resolved["preprocess"]
    assert (pp["first_sample"], pp["stop_sample"]) == (0, N_SAMPLES)
    assert pp["phase_shift"] == "neuropixels_1.0" and pp["time_offset_s"] == 0
    reference = in_brain_channels(Y_RANGE_UM, drop=(191,)).tolist()
    assert pp["reference_channel_ids"] == reference
    assert [g["stream_value"] for g in resolved["groups"]] == [[1000.0, 1320.0], [1320.0, 1640.0]]
    expected = raw_nwb.preprocess_range(
        str(sim["path"]),
        SERIES,
        0,
        N_SAMPLES,
        raw_nwb.bandpass_sos([300.0, 6000.0], FS),
        reference,
        raw_nwb.np1_sample_shifts(384),
    )
    for group in resolved["groups"]:
        np.testing.assert_array_equal(
            np.load(group["recording_id"]), expected[:, group["channel_ids"]]
        )


def test_units_table_round_trip(sim):
    from pynwb import NWBHDF5IO

    with NWBHDF5IO(str(sim["path"]), "r") as io:
        nwbfile = io.read()
        tables = {
            "sorted": nwbfile.units,
            "unsorted": nwbfile.processing["ground_truth"]["unsorted_units"],
        }
        for kind, table in tables.items():
            units = sim[f"{kind}_units"]
            df = table.to_dataframe()
            assert df.index.tolist() == [t.unit_id for t, _ in units]
            for (target, times), (_, row) in zip(units, df.iterrows(), strict=True):
                np.testing.assert_array_equal(np.asarray(row["spike_times"]), times)
                for field in ("kind", "peak_y_um", "amp_uv", "rate_hz", "information_bits"):
                    assert row[field] == getattr(target, field)
