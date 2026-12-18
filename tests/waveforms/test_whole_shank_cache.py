"""The whole-shank cache builder reproduces the cache made for the real gio053 session."""

import importlib.util
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "build_whole_shank_cache.py"
PUBLIC = Path("/cumulus/edeno/lowocc/benchmark/public")
REAL_SESSION = PUBLIC / "data" / "gio053_npI3_20190421_vr"
REAL_CACHE = PUBLIC / "shank" / "session_r260" / "cache_thr60.npz"
# Eleven seconds of the real session's samples, across the start of its time window (sample 150,000) and
# two stretches the block extraction dropped as probe-wide events.
SLICE = (120_000, 450_000)


def _load_script():
    spec = importlib.util.spec_from_file_location("build_whole_shank_cache", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def _read_rows(npz: Path, name: str, start: int, stop: int) -> np.ndarray:
    """Rows ``start..stop-1`` of a 2-D array stored in an uncompressed ``.npz``, without loading the rest."""
    with zipfile.ZipFile(npz) as archive, archive.open(name + ".npy") as member:
        assert np.lib.format.read_magic(member) == (1, 0)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
        assert not fortran
        row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
        member.seek(member.tell() + start * row_bytes)
        rows = np.frombuffer(member.read((stop - start) * row_bytes), dtype)
    return rows.reshape(stop - start, *shape[1:])


@pytest.mark.skipif(not REAL_CACHE.exists(), reason="the real gio053 session is on the lab hosts")
def test_whole_shank_cache_reproduces_real():
    build = _load_script()
    session = build.open_session(REAL_SESSION)
    spikes = build.whole_shank_spikes(
        session, threshold=60.0, radius_um=260.0, start=SLICE[0], stop=SLICE[1]
    )

    real = np.load(REAL_CACHE)
    time = real["times_0"]
    first, last = np.searchsorted(
        time, [session.sample_time(SLICE[0]), session.sample_time(SLICE[1])]
    )
    assert last - first > 20_000  # the slice holds enough spikes to say something
    assert spikes.n_dropped_probe_wide > 0  # and some the extraction dropped as probe-wide events

    np.testing.assert_array_equal(session.locations, real["contact_locations_0"])
    np.testing.assert_array_equal(spikes.time, time[first:last])
    np.testing.assert_array_equal(spikes.channel, real["channel_0"][first:last])
    np.testing.assert_array_equal(spikes.marks, _read_rows(REAL_CACHE, "marks_0", first, last))
