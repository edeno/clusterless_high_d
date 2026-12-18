"""A simulated Neuropixels 1.0 recording written as an NWB file with the real gio053 file's layout.

The real extraction (``lowocc/benchmark/public/extract``: ``resolve_public.py``, ``preprocess_raw.py``) reads
the file unchanged, so the paths and electrode-table columns are the real file's: int16 counts at
``acquisition/ElectricalSeries``, electrodes in hardware order with ``shank_electrode_number`` 0..383, and the
position SpatialSeries at ``processing/behavior/Position/position``. Of the planted units, the copies of real
sorted units go in ``units`` (where the real file has its sorting) and the unsorted ones in a ``ground_truth``
processing module.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import yaml
from numpy.typing import NDArray

from clusterless_high_d.mearec_sim.population import EXTRACT_DIR, UnitTarget

SERIES = "acquisition/ElectricalSeries"
POSITION = "processing/behavior/Position/position"
ELECTRODES = "general/extracellular_ephys/electrodes"
N_CHANNELS = 384
# HDF5 chunk: 8192 x 384 int16 = 6.3 MB, every channel (the extraction reads whole rows)
CHUNK_SAMPLES = 8192
# samples per read_chunk call (~8.7 s at 30 kHz, 201 MB of int16)
BUFFER_SAMPLES = 32 * CHUNK_SAMPLES
TARGET_COLUMNS = {
    "kind": "sorted (copied from a real sorted unit) or unsorted (background)",
    "peak_y_um": "target hardware depth of the peak contact, um",
    "amp_uv": "target peak amplitude (minus the most negative value of the band-passed mean waveform), uV",
    "rate_hz": "target mean rate while running, Hz",
    "information_bits": "target spatial information per spike, bits",
}


def _decode(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _counts_iterator(
    read_chunk: Callable[[int, int], NDArray], n_samples: int, buffer_samples: int
):
    from hdmf.data_utils import GenericDataChunkIterator

    class CountsIterator(GenericDataChunkIterator):
        """Buffers of ``read_chunk`` output, every channel at once, so no more than one buffer is in memory."""

        def __init__(self):
            super().__init__(
                chunk_shape=(min(CHUNK_SAMPLES, n_samples), N_CHANNELS),
                buffer_shape=(min(buffer_samples, n_samples), N_CHANNELS),
            )

        def _get_data(self, selection):
            rows, columns = selection
            block = np.asarray(read_chunk(rows.start, rows.stop))
            if block.dtype != np.int16 or block.shape != (rows.stop - rows.start, N_CHANNELS):
                raise ValueError(
                    f"read_chunk({rows.start}, {rows.stop}) gave {block.dtype} {block.shape}: "
                    f"need int16 ({rows.stop - rows.start}, {N_CHANNELS})"
                )
            return block[:, columns]

        def _get_maxshape(self):
            return (n_samples, N_CHANNELS)

        def _get_dtype(self):
            return np.dtype(np.int16)

    return CountsIterator()


def _add_real_electrodes(nwbfile, real_nwb: Path) -> None:
    """Device, electrode groups and electrode-table rows of the real ElectricalSeries' channels, in its channel order."""
    from hdmf.utils import get_docval
    from pynwb import NWBFile

    if str(EXTRACT_DIR) not in sys.path:
        sys.path.append(str(EXTRACT_DIR))
    from raw_nwb import read_electrodes

    el = read_electrodes(str(real_nwb), SERIES)
    if not np.array_equal(el["shank_electrode_number"], np.arange(N_CHANNELS)):
        raise ValueError(
            f"{real_nwb}: series channels are not in hardware order 0..{N_CHANNELS - 1}"
        )
    standard = {d["name"] for d in get_docval(NWBFile.add_electrode)} - {
        "group",
        "id",
        "enforce_unique_id",
    }
    columns = [name for name in el if name not in ("row", "id", "group_name")]
    groups = {}
    with h5py.File(real_nwb, "r") as f:
        for name in sorted(set(el["group_name"])):
            g = f[f"general/extracellular_ephys/{name}"]
            device = g["device"]
            device_name = device.name.split("/")[-1]
            if device_name not in nwbfile.devices:
                nwbfile.create_device(
                    name=device_name,
                    description=_decode(device.attrs.get("description", "")) or None,
                )
            groups[name] = nwbfile.create_electrode_group(
                name=name,
                description=_decode(g.attrs["description"]),
                location=_decode(g.attrs["location"]),
                device=nwbfile.devices[device_name],
            )
        for name in columns:
            if name not in standard:
                nwbfile.add_electrode_column(
                    name=name, description=_decode(f[ELECTRODES][name].attrs["description"])
                )
    for i in range(N_CHANNELS):
        nwbfile.add_electrode(
            id=int(el["id"][i]),
            group=groups[el["group_name"][i]],
            **{name: el[name][i].item() for name in columns},
        )


def _add_position(
    nwbfile, real_nwb: Path, window_s: tuple[float, float], last_time_s: float
) -> None:
    """The real position samples in ``window_s``, re-timed to start at ``window_s[0]`` = 0."""
    from pynwb.behavior import Position, SpatialSeries

    with h5py.File(real_nwb, "r") as f:
        real = f[POSITION]
        t = real["timestamps"][:]
        keep = (t >= window_s[0]) & (t <= window_s[1]) & (t - window_s[0] <= last_time_s)
        data = real["data"]
        series = SpatialSeries(
            name=POSITION.split("/")[-1],
            data=data[:][keep],
            timestamps=t[keep] - window_s[0],
            unit=_decode(data.attrs["unit"]),
            conversion=float(data.attrs["conversion"]),
            resolution=float(data.attrs["resolution"]),
            reference_frame=_decode(real["reference_frame"][()]),
            description=_decode(real.attrs["description"]),
            comments=_decode(real.attrs["comments"]),
        )
        module_description = _decode(f["processing/behavior"].attrs["description"])
    module = nwbfile.create_processing_module(name="behavior", description=module_description)
    module.add(Position(name=POSITION.split("/")[-2], spatial_series=series))


def _fill_units(table, units: list[tuple[UnitTarget, NDArray]], duration_s: float) -> None:
    for name, description in TARGET_COLUMNS.items():
        table.add_column(name=name, description=description)
    for target, times in units:
        times = np.asarray(times, float)
        if len(times) and (times.min() < 0 or times.max() >= duration_s):
            raise ValueError(
                f"unit {target.unit_id}: spike times outside the simulated clock [0, {duration_s}) s"
            )
        fields = {k: v for k, v in dataclasses.asdict(target).items() if k != "unit_id"}
        table.add_unit(id=target.unit_id, spike_times=times, **fields)


def write_simulated_nwb(
    path: Path,
    read_chunk: Callable[[int, int], NDArray],
    n_samples: int,
    *,
    fs: float,
    uv_per_count: float,
    real_nwb: Path,
    window_s: tuple[float, float],
    sorted_units: list[tuple[UnitTarget, NDArray]],
    unsorted_units: list[tuple[UnitTarget, NDArray]],
    buffer_samples: int = BUFFER_SAMPLES,
) -> None:
    """Write a simulated recording with the real file's layout.

    The voltage is written uncompressed (speed matters more than size here), in ``CHUNK_SAMPLES`` x 384 HDF5
    chunks, by calling ``read_chunk`` on consecutive ranges of at most ``buffer_samples`` samples.

    Parameters
    ----------
    path : Path
        Output file.
    read_chunk : Callable[[int, int], NDArray]
        ``read_chunk(start, stop)`` returns samples [start, stop) as int16 counts, shape (stop - start, 384),
        hardware channel order, ADC offsets already applied (``hardware.apply_np1_adc_delays`` then
        ``hardware.to_counts``; the caller keeps the clip count).
    n_samples : int
        Samples in the recording; the clock starts at 0 s at sample 0.
    fs : float
        Sampling rate, Hz.
    uv_per_count : float
        uV per count, stored as the series ``conversion`` (V per count).
    real_nwb : Path
        Real NWB file whose electrode table, device, groups and position series are copied.
    window_s : tuple[float, float]
        Simulated window in the real position clock. Position samples in it are copied with the window start
        subtracted; samples after the last voltage sample, ``(n_samples - 1) / fs``, are left out so the position
        lies inside the series, as ``resolve_public.py`` requires.
    sorted_units, unsorted_units : list of (UnitTarget, NDArray)
        Each unit's target and spike times (s, simulated clock, inside [0, n_samples / fs)). Sorted units go in
        ``units``, unsorted in ``processing/ground_truth/unsorted_units``, ids ``unit_id``, with the target fields
        as columns. An empty list writes no table.
    buffer_samples : int
        Samples per ``read_chunk`` call: a multiple of ``CHUNK_SAMPLES``.
    """
    from pynwb import NWBHDF5IO, NWBFile
    from pynwb.ecephys import ElectricalSeries
    from pynwb.misc import Units

    if buffer_samples % CHUNK_SAMPLES:
        raise ValueError(
            f"buffer_samples {buffer_samples}: need a multiple of CHUNK_SAMPLES ({CHUNK_SAMPLES})"
        )
    with h5py.File(real_nwb, "r") as f:
        start_time = datetime.fromisoformat(_decode(f["session_start_time"][()]))
        real_identifier = _decode(f["identifier"][()])
    nwbfile = NWBFile(
        session_description=f"MEArec simulation of {Path(real_nwb).name} ({real_identifier}), window {list(window_s)} s",
        identifier=f"mearec-sim-{Path(path).stem}",
        session_start_time=start_time,
    )
    _add_real_electrodes(nwbfile, Path(real_nwb))
    region = nwbfile.create_electrode_table_region(
        region=list(range(N_CHANNELS)), description="electrode_table_region"
    )
    nwbfile.add_acquisition(
        ElectricalSeries(
            name=SERIES.split("/")[-1],
            data=_counts_iterator(read_chunk, n_samples, buffer_samples),
            electrodes=region,
            starting_time=0.0,
            rate=float(fs),
            conversion=uv_per_count * 1e-6,
            description="Simulated (MEArec) Neuropixels 1.0 AP-band counts: NP1.0 ADC offsets applied, 10-bit",
        )
    )
    _add_position(nwbfile, Path(real_nwb), window_s, (n_samples - 1) / fs)
    duration_s = n_samples / fs
    if sorted_units:
        nwbfile.units = Units(name="units", description="Planted copies of the real sorted units")
        _fill_units(nwbfile.units, sorted_units, duration_s)
    if unsorted_units:
        table = Units(name="unsorted_units", description="Planted unsorted (background) units")
        _fill_units(table, unsorted_units, duration_s)
        nwbfile.create_processing_module(
            name="ground_truth", description="Planted units not in the sorting"
        ).add(table)
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwbfile)


def write_sim_spec(
    template: Path, out: Path, nwb: Path, session: str, y_range_um: tuple[float, float]
) -> Path:
    """Extraction spec for a simulated file: the template with its file, session, window and depth range set.

    ``session``, ``nwb_file_name``, ``recording.raw_nwb`` and ``position.nwb`` name the simulated file;
    ``recording.time_offset_s`` is 0 (one clock); ``window`` spans the file's position samples;
    ``recording.streams.depth_range_um`` is ``y_range_um``, which must hold a whole number of
    ``depth_block_um`` blocks. Every other key is the template's.

    Returns
    -------
    Path
        ``out``.
    """
    spec = yaml.safe_load(Path(template).read_text())
    nwb = Path(nwb).absolute()
    rec = spec["recording"]
    lo, hi = (float(v) for v in y_range_um)
    blocks = (hi - lo) / float(rec["streams"]["depth_block_um"])
    if blocks < 1 or blocks != round(blocks):
        raise ValueError(
            f"y_range_um {y_range_um}: need a whole number of depth_block_um "
            f"({rec['streams']['depth_block_um']} um) blocks"
        )
    with h5py.File(nwb, "r") as f:
        t = f[spec["position"]["series"]]["timestamps"][:]
    spec.update(session=session, nwb_file_name=nwb.name, window=[0.0, float(t[-1] - t[0])])
    rec.update(raw_nwb=str(nwb), time_offset_s=0)
    rec["streams"]["depth_range_um"] = [lo, hi]
    spec["position"]["nwb"] = str(nwb)
    Path(out).write_text(yaml.safe_dump(spec, sort_keys=False))
    return Path(out)
