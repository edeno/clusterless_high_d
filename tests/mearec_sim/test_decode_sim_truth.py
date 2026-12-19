"""decode_sim_truth's real-spike control: the real units' spikes on the simulated session's clock."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "decode_sim_truth.py"


@pytest.fixture(scope="module")
def decode_sim_truth():
    pytest.importorskip("non_local_detector")
    spec = importlib.util.spec_from_file_location("decode_sim_truth", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def real_units(tmp_path):
    """Three real units, row-indexed as the real NWB units table."""
    path = tmp_path / "units.npz"
    trains = [[10.5, 11.0], [12.0], [10.2, 13.0, 14.0]]
    np.savez(
        path,
        spike_times=np.concatenate(trains),
        spike_times_index=np.cumsum([len(t) for t in trains]),
    )
    return path


def test_same_takes_the_simulated_unit_ids_shifted_to_the_window(decode_sim_truth, real_units):
    from clusterless_high_d.mearec_sim.provenance import file_digest

    spikes, inputs = decode_sim_truth.real_unit_spikes(real_units, np.array([2, 0]), 10.0, "same")
    np.testing.assert_allclose(spikes[0], [0.2, 3.0, 4.0])
    np.testing.assert_allclose(spikes[1], [0.5, 1.0])
    assert inputs["real_units"]["sha256"] == file_digest(real_units)
    assert (inputs["real_spikes"], inputs["window_start_s"]) == ("same", 10.0)


def test_all_takes_every_real_unit(decode_sim_truth, real_units):
    spikes, inputs = decode_sim_truth.real_unit_spikes(real_units, np.array([2]), 10.0, "all")
    assert [len(s) for s in spikes] == [2, 1, 3]
    np.testing.assert_allclose(spikes[1], [2.0])
    assert inputs["real_spikes"] == "all"


def test_parser_takes_the_real_spike_modes(decode_sim_truth):
    args = decode_sim_truth.build_parser().parse_args(
        ["run", "2", "o.json", "--real-spikes", "all"]
    )
    assert args.real_spikes == "all"
    assert decode_sim_truth.build_parser().parse_args(["run", "2", "o.json"]).real_spikes is None
    with pytest.raises(SystemExit):
        decode_sim_truth.build_parser().parse_args(["run", "2", "o.json", "--real-spikes", "x"])
