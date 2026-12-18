"""Ring map and beamforming of a source with the heights of the feeds."""

import inspect

import numpy as np
import pytest
from chord_util.layout import enu_positions
from draco.analysis import beamform
from draco.analysis import ringmapmaker as draco_ringmapmaker
from draco.core import containers
from draco.util import tools
from draco.util.interferometry import fringestop_phase

from chord_pipeline.analysis.ringmapmaker import RingMapMaker
from chord_pipeline.core.telescope import CHORDPathfinder

NPIX = 512
T0 = 1793961119.9
# The pointing of the pathfinder, and far from it
DECS = [22.0, 5.0, 41.0, 60.0]


def _telescope(tmp_path, tilted):
    """Two rows of four dishes, on a grid that is level or tilted as the pathfinder's."""
    x = np.array([0.99997434, -0.00003754, -0.00716332])
    y = np.array([0.0000654, 0.99999243, 0.00388963])
    grid = np.array([[6.3 * (d % 4), 8.5 * (d // 4), 0.0] for d in range(8)])
    enu = enu_positions(grid, [x, y, np.cross(x, y)] if tilted else None)
    rows = [
        f"A0{d + 1}{pol} {d + 8 * p} {e} {n} {u} {pol} {grid[d, 0]} {grid[d, 1]}"
        for p, pol in enumerate("XY")
        for d, (e, n, u) in enumerate(enu)
    ]
    path = tmp_path / f"layout_{tilted}.txt"
    path.write_text("\n".join(["# the columns of chord_util.layout", *rows]) + "\n")
    return CHORDPathfinder.from_config(
        {
            "layout_file": str(path),
            "channel_range": [5700, 5703],
            "freq_start": 300.0,
            "auto_correlations": True,
        }
    )


def _set(dset, full):
    """Set a dataset distributed over its first axis from the full array."""
    arr = dset[:]
    start = arr.local_offset[0]
    arr.local_array[:] = full[start : start + arr.local_shape[0]]


def _full(dset):
    arr = dset[:]
    return arr.allgather() if hasattr(arr, "allgather") else np.asarray(arr)


def _transit(tel, dec, ntime=21):
    """Calibrated visibilities of a 1 Jy source during its transit, one per baseline."""
    times = T0 + 30.0 * (np.arange(ntime) - ntime // 2)
    lsa = tel.unix_to_lsa(times)
    ra = lsa[ntime // 2]
    nbase = len(tel.baselines)

    freq = np.zeros(len(tel.frequencies), dtype=[("centre", "<f8"), ("width", "<f8")])
    freq["centre"], freq["width"] = tel.frequencies, 3200.0 / 16384
    prod = np.array(
        list(zip(*np.triu_indices(tel.nfeed))),
        dtype=[("input_a", "<u2"), ("input_b", "<u2")],
    )
    lookup = {(a, b): i for i, (a, b) in enumerate(prod.tolist())}
    stack = np.zeros(nbase, dtype=[("prod", "<u4"), ("conjugate", "u1")])
    for i, (a, b) in enumerate(tel.uniquepairs):
        stack[i] = (lookup[min(a, b), max(a, b)], a > b)
    reverse = np.zeros(len(prod), dtype=[("stack", "<u4"), ("conjugate", "u1")])
    for i, (a, b) in enumerate(prod.tolist()):
        reverse[i] = (max(tel.feedmap[a, b], 0), tel.feedconj[a, b])

    ts = containers.TimeStream(
        freq=freq,
        input=tel.input_index,
        prod=prod,
        stack=stack,
        reverse_map_stack=reverse,
        time=times,
    )
    ts.redistribute("freq")
    ts.input_flags[:] = 1.0

    uvw = tel.baselines_enu.T[:, None, :, None] * tel.frequencies[:, None, None]
    ha = np.radians((lsa - ra + 180.0) % 360.0 - 180.0)
    vis = fringestop_phase(
        ha, np.radians(tel.latitude), np.radians(dec), *(uvw / 299.792458)
    ).conj()
    pol = np.asarray(tel.polarisation)[tel.uniquepairs]
    vis = vis * (pol[:, 0] == pol[:, 1])[:, None]
    _set(ts.vis, vis.astype(np.complex64))
    _set(ts.weight, np.ones(vis.shape, dtype=np.float32))
    return ts, ra


def _ringmap(cls, tel, ts, **params):
    task = cls()
    task.read_config({"npix": NPIX, "single_beam": True, **params})
    task.setup(tel)
    return task.process(ts)


def _dec_of_a_row(tel, dec):
    """The declination of the row of the map nearest to `dec`, and its index."""
    el = np.linspace(-1.0, 1.0, NPIX)
    row = np.argmin(np.abs(el - np.sin(np.radians(dec - tel.latitude))))
    return tel.latitude + np.degrees(np.arcsin(el[row])), row


@pytest.mark.parametrize("weight", ["natural", "hamming", "inverse_variance"])
@pytest.mark.parametrize("dec", DECS)
def test_ringmap_of_a_tilted_array(tmp_path, dec, weight):
    tel = _telescope(tmp_path, tilted=True)
    dec, row = _dec_of_a_row(tel, dec)
    ts, _ = _transit(tel, dec)
    mid = len(ts.time) // 2

    rm = _ringmap(RingMapMaker, tel, ts, weight=weight)
    pol = list(rm.index_map["pol"])
    for p in ("XX", "YY"):
        # 1 Jy at the position of the source, at any declination
        beam = _full(rm.map)[0, pol.index(p), :, mid]
        assert np.allclose(beam[:, row], 1.0, atol=1e-4)
        assert np.all(np.argmax(beam, axis=-1) == row)

    # The task of draco takes the array as level
    rm = _ringmap(draco_ringmapmaker.RingMapMaker, tel, ts, weight=weight)
    assert np.all(_full(rm.map)[0, pol.index("XX"), :, mid, row] < 0.98)


@pytest.mark.parametrize("weight", ["natural", "triangular", "inverse_variance"])
def test_ringmap_of_a_level_array_is_that_of_draco(tmp_path, weight):
    tel = _telescope(tmp_path, tilted=False)
    ts, _ = _transit(tel, 25.0)
    for params in ({}, {"scaled": True}, {"include_auto": True}, {"precision": 32}):
        new = _ringmap(RingMapMaker, tel, ts, weight=weight, **params)
        old = _ringmap(
            draco_ringmapmaker.RingMapMaker, tel, ts, weight=weight, **params
        )
        for name in ("map", "weight", "rms"):
            assert np.allclose(_full(new[name]), _full(old[name]), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(
    "baselines_enu" not in inspect.getsource(tools.baseline_vector),
    reason="this draco does not use the heights",
)
@pytest.mark.parametrize("dec", DECS)
def test_beamforming_of_a_tilted_array(tmp_path, dec):
    tel = _telescope(tmp_path, tilted=True)
    ts, ra = _transit(tel, dec)

    cat = containers.SourceCatalog(object_id=np.array(["source"]))
    cat["position"]["ra"][:], cat["position"]["dec"][:] = ra, dec
    cat.attrs["coordinates"] = "CIRS"

    task = beamform.BeamFormCat()
    # Every time of the transit, without the primary beam
    task.read_config(
        {
            "polarization": "copol",
            "timetrack": 240.0,
            "collapse_ha": False,
            "no_beam_model": True,
            "weight": "natural",
        }
    )
    task.setup(tel, ts)
    beam = _full(task.process(cat).beam)
    assert np.allclose(beam[beam != 0], 1.0, atol=1e-3)
