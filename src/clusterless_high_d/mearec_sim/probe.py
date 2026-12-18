"""The Neuropixels 1.0 probe as MEArec sees it, in the real extraction's geometry and channel order."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

N_CHANNELS = 384
LAST_IN_BRAIN_Y_UM = 3200.0  # the real session keeps hardware channels 0-319 (depth 0-3,200 um)
DROPPED_CHANNELS = (191,)


def np1_hardware_locations() -> NDArray[np.float64]:
    """Neuropixels 1.0 contact (x, y) in um for hardware channels 0..383, shape (384, 2).

    Same rule as the extraction's ``raw_nwb.np1_locations``: x = 32 (e % 2) + 16 ((e // 2 + 1) % 2),
    y = 20 (e // 2).
    """
    e = np.arange(N_CHANNELS)
    return np.column_stack([32 * (e % 2) + 16 * ((e // 2 + 1) % 2), 20 * (e // 2)]).astype(
        np.float64
    )


def mearec_to_hardware_order(mearec_positions: NDArray) -> NDArray[np.intp]:
    """Index of the MEArec contact of each hardware channel.

    Parameters
    ----------
    mearec_positions : (384, 3) contact (x, y, z) in um as MEArec stores them. For the plane-yz probe
        ``register_np1_probe`` writes, y is the hardware y (along the shank) and z the hardware x,
        each shifted by a constant because MEAutility centres a probe it loads by name (see ``mearec_offset``).

    Returns
    -------
    (384,) ``order`` such that ``mearec_positions[order][:, [2, 1]]`` equals ``np1_hardware_locations()``
    up to that shift.
    """
    pos = np.asarray(mearec_positions, dtype=float)
    # MEAutility centres a probe loaded by name; hardware coordinates start at 0, so undo the shift
    mearec_xy = pos[:, [2, 1]] - pos[:, [2, 1]].min(axis=0)
    hardware = np1_hardware_locations()
    if mearec_xy.shape != hardware.shape:
        raise ValueError(f"expected {hardware.shape[0]} contacts, got {mearec_xy.shape[0]}")
    key = lambda xy: np.lexsort((xy[:, 0], xy[:, 1]))  # noqa: E731  sort by y, then x
    from_mearec, from_hardware = key(mearec_xy), key(hardware)
    if not np.allclose(mearec_xy[from_mearec], hardware[from_hardware], atol=1e-6):
        raise ValueError("MEArec contact positions do not match the Neuropixels 1.0 layout")
    order = np.empty(N_CHANNELS, dtype=np.intp)
    order[from_hardware] = from_mearec
    return order


def mearec_offset(mearec_positions: NDArray) -> NDArray[np.float64]:
    """(y, x) shift in um from hardware coordinates to MEArec's, ``mearec = hardware + offset``."""
    return np.asarray(mearec_positions, dtype=float)[:, [1, 2]].min(
        axis=0
    ) - np1_hardware_locations()[:, [1, 0]].min(axis=0)


def register_np1_probe(name: str) -> Path:
    """Write the NP1.0 layout as a MEAutility probe called ``name`` and return the YAML path.

    MEAutility finds probes by name in its package ``electrodes`` folder, so the file goes there; the caller
    removes it when done. Contacts are in hardware-channel order on plane ``yz``: (x, y, z) = (0, y, x).
    MEAutility centres a probe loaded by name, so MEArec's coordinates are shifted; see ``mearec_offset``.
    """
    import MEAutility
    import yaml

    hardware = np1_hardware_locations()
    probe = {
        "electrode_name": name,
        "description": "Neuropixels 1.0, hardware-channel order, x across / y along the shank",
        "pos": np.column_stack([np.zeros(N_CHANNELS), hardware[:, 1], hardware[:, 0]]).tolist(),
        "plane": "yz",
        "shape": "square",
        "size": 6,
        "type": "mea",
    }
    path = Path(MEAutility.__file__).parent / "electrodes" / f"{name}.yaml"
    path.write_text(yaml.safe_dump(probe))
    return path


def in_brain_channels(
    y_range_um: tuple[float, float] = (0.0, LAST_IN_BRAIN_Y_UM),
    drop: tuple[int, ...] = DROPPED_CHANNELS,
) -> NDArray[np.intp]:
    """Hardware channels with y in ``[lo, hi)`` um, minus ``drop``, ascending."""
    y = np1_hardware_locations()[:, 1]
    keep = (y >= y_range_um[0]) & (y < y_range_um[1])
    keep[list(drop)] = False
    return np.flatnonzero(keep)
