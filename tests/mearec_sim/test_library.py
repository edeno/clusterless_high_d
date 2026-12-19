"""A built template library keeps its channel axis in hardware order.

Needs the generation env and the template library ``conftest.TEMPLATE_LIBRARY`` from ``scripts/mearec_build_templates.py``; see
``test_probe.py`` for the command. With MEAREC_GEN_ENV=1 a missing module or library fails the test.
"""

import json
import os

import numpy as np
import pytest

from clusterless_high_d.mearec_sim.probe import np1_hardware_locations

from .conftest import TEMPLATE_LIBRARY

LIBRARY = TEMPLATE_LIBRARY


@pytest.fixture(scope="module")
def library(require_module):
    mearec = require_module("MEArec")
    if not (LIBRARY / "templates.h5").exists():
        message = f"no template library at {LIBRARY}"
        if os.environ.get("MEAREC_GEN_ENV") == "1":
            pytest.fail(message)
        pytest.skip(message)
    tempgen = mearec.load_templates(LIBRARY / "templates.h5", verbose=False)
    offset = json.loads((LIBRARY / "manifest.json").read_text())["mearec_offset_um"]
    return {
        "templates": np.asarray(tempgen.templates),  # (n_units, 384, n_samples)
        "soma": np.asarray(tempgen.locations),  # (n_units, 3) x, y, z in MEArec (centred) um
        "positions": np.asarray(tempgen.info["electrodes"]["pos"]),  # (384, 3)
        "offset_y": offset["y"],
    }


def peak_channel_depth_error(templates, soma, offset_y):
    """|y of the channel with the largest deflection - y of the soma|, um, per unit; both in hardware depth."""
    peak_channel = np.abs(templates).max(axis=-1).argmax(axis=-1)
    return np.abs(np1_hardware_locations()[peak_channel, 1] - (soma[:, 1] - offset_y))


def test_stored_contacts_are_the_hardware_layout(library):
    pos = library["positions"]
    np.testing.assert_array_equal(pos[:, 0], 0.0)
    np.testing.assert_array_equal(pos[:, [2, 1]], np1_hardware_locations())


def test_peak_channels_sit_at_the_soma_depth_in_hardware_order(library):
    error = peak_channel_depth_error(library["templates"], library["soma"], library["offset_y"])
    assert np.median(error) < 12 and error.max() < 40  # observed 5 and 23 um


@pytest.mark.parametrize("shift", [5, 10])
def test_the_depth_check_catches_a_shifted_channel_axis(library, shift):
    shifted = np.roll(library["templates"], shift, axis=1)
    error = peak_channel_depth_error(shifted, library["soma"], library["offset_y"])
    assert np.median(error) > 12  # the same bound as above must fail
