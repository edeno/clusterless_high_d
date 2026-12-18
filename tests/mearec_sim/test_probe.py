r"""The Neuropixels 1.0 probe MEArec simulates on matches the real extraction's geometry and channel order.

``test_mearec_order_maps_to_hardware_order`` and ``test_library.py`` need MEAutility and MEArec, which the
decode ``.venv`` lacks, so there they skip. Run them where they matter, with MEAREC_GEN_ENV=1 so that a missing
module or library fails instead of skipping::

    cd /cumulus/edeno/clusterless_high_d-waveforms && PYTHONPATH=src MEAREC_GEN_ENV=1 \
      ~/.local/bin/uv run --no-project --python 3.11 --with "NEURON<9" --with MEArec==1.11.0 --with LFPy \
      --with MEAutility --with pynwb --with h5py --with pyyaml --with numpy --with scipy --with pytest \
      python -m pytest tests/mearec_sim -q -p no:cacheprovider -c /dev/null --rootdir .
"""

import json
import sys

import numpy as np

from clusterless_high_d.mearec_sim.probe import (
    in_brain_channels,
    mearec_offset,
    mearec_to_hardware_order,
    np1_hardware_locations,
    register_np1_probe,
)

EXTRACT = "/cumulus/edeno/lowocc/benchmark/public/extract"
RESOLVED = "/cumulus/edeno/lowocc/benchmark/public/data/gio053_npI3_20190421_vr/resolved.json"


def test_np1_locations_match_real_extraction():
    sys.path.insert(0, EXTRACT)
    try:
        import raw_nwb
    finally:
        sys.path.remove(EXTRACT)
    np.testing.assert_array_equal(np1_hardware_locations(), raw_nwb.np1_locations(np.arange(384)))


def test_mearec_order_maps_to_hardware_order(require_module):
    mu = require_module("MEAutility")
    name = f"np1_test_{np.random.default_rng().integers(1 << 30)}"
    path = register_np1_probe(name)
    try:
        positions = mu.return_mea(
            name
        ).positions  # (384, 3), (x, y, z); plane yz puts the shank axis on y
    finally:
        path.unlink()
    assert positions.shape == (384, 3)
    np.testing.assert_allclose(positions[:, 0], 0.0)
    hardware = np1_hardware_locations()
    order = mearec_to_hardware_order(positions)
    assert sorted(order) == list(range(384))
    shift = positions[order][:, [2, 1]] - hardware  # x is z, y is y; MEAutility centres the probe
    np.testing.assert_allclose(shift, np.broadcast_to(shift[0], shift.shape), atol=1e-6)
    np.testing.assert_allclose(shift[0], mearec_offset(positions)[::-1], atol=1e-6)
    assert abs(shift[0, 1]) > 1000  # the centring is real, not a no-op


def test_mearec_order_recovers_a_shuffled_probe():
    hardware = np1_hardware_locations()
    perm = np.random.default_rng(0).permutation(384)
    shuffled = np.column_stack([np.zeros(384), hardware[perm, 1], hardware[perm, 0]])
    order = mearec_to_hardware_order(shuffled)
    np.testing.assert_array_equal(order, np.argsort(perm))
    np.testing.assert_array_equal(shuffled[order][:, [2, 1]], hardware)


def test_in_brain_channels():
    channels = in_brain_channels()
    assert len(channels) == 319 and 191 not in channels and channels.max() == 319
    streams = [c for g in json.load(open(RESOLVED))["groups"] for c in g["channel_ids"]]
    np.testing.assert_array_equal(np.sort(streams), np.arange(320))
    np.testing.assert_array_equal(channels, np.setdiff1d(streams, [191]))


def test_in_brain_channels_range_and_drop():
    sub = in_brain_channels(y_range_um=(1000.0, 1640.0), drop=())
    y = np1_hardware_locations()[sub, 1]
    assert len(sub) == 64 and y.min() == 1000 and y.max() == 1620
