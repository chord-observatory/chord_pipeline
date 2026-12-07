"""Tests for chord_pipeline.core.dataquery (QueryAcquisitions, QueryInputs).

These work under MPI too, e.g. ``mpirun -np 3 python -m pytest tests``.
"""

import datetime
import os

import numpy as np
import pytest
from caput import mpiarray
from caput.util import mpitools

from chord_pipeline.core import dataquery
from chord_pipeline.core.container import CHORDTimeStream, InputMap
from chord_pipeline.core.dataquery import QueryAcquisitions, QueryInputs


def _query(**params):
    task = QueryAcquisitions()
    task.read_config(params)
    return task.setup()


@pytest.fixture(scope="module")
def tstream(acq):
    _, files, _ = acq
    return CHORDTimeStream.from_xengine_files(files)


def _set_input_flags(ts, row, value):
    """Set the real-time flags of one input (all times), on every rank."""
    flags = ts.input_flags[:]
    if isinstance(flags, mpiarray.MPIArray):
        local = flags.local_array
        start = flags.local_offset[0]
        if start <= row < start + local.shape[0]:
            local[row - start] = value
    else:
        flags[row] = value


# QueryAcquisitions
# -----------------


def test_query_data_root(acq, monkeypatch):
    root, files, _ = acq
    name = os.path.basename(os.path.dirname(files[0]))
    assert _query(acquisition=name, data_root=str(root)) == files
    assert _query(acquisition=[os.path.dirname(files[0])]) == files
    monkeypatch.setenv(dataquery.DATA_ROOT_ENV, str(root))
    assert _query(acquisition="acq_2026*") == files
    assert _query(acquisition=name, file_range=[1, 3]) == files[1:3]


def test_query_no_root(monkeypatch):
    monkeypatch.delenv(dataquery.DATA_ROOT_ENV, raising=False)
    monkeypatch.setattr(dataquery, "DEFAULT_DATA_ROOTS", ("/nonexistent/chord",))
    with pytest.raises(RuntimeError, match="CHORD_DATA_ROOT"):
        _query(acquisition="acq_20260911_232919_986789057")


def test_query_default_roots(acq, tmp_path, monkeypatch):
    # The first existing default directory is used; the environment variable wins
    root, files, _ = acq
    name = os.path.basename(os.path.dirname(files[0]))
    monkeypatch.delenv(dataquery.DATA_ROOT_ENV, raising=False)
    monkeypatch.setattr(
        dataquery, "DEFAULT_DATA_ROOTS", ("/nonexistent/chord", str(root))
    )
    assert dataquery.resolve_data_root() == str(root)
    assert _query(acquisition=name) == files
    monkeypatch.setenv(dataquery.DATA_ROOT_ENV, str(tmp_path))
    assert dataquery.resolve_data_root() == str(tmp_path)
    assert dataquery.resolve_data_root("/given") == "/given"


def test_query_time_range(acq):
    root, files, _ = acq
    name = os.path.basename(os.path.dirname(files[0]))
    spans = [dataquery.file_time_range(f) for f in files]
    # Only the middle file overlaps its own span shrunk by a little
    t0, t1 = spans[1][0] + 1e-3, spans[1][1] - 1e-3
    assert (
        _query(acquisition=name, data_root=str(root), start_time=t0, end_time=t1)
        == files[1:2]
    )
    iso = np.datetime_as_string(np.datetime64(int(spans[1][0] * 1e6), "us")) + "Z"
    assert _query(acquisition=name, data_root=str(root), start_time=iso) == files[1:]


def test_query_source_window(acq, monkeypatch):
    root, files, _ = acq
    name = os.path.basename(os.path.dirname(files[0]))
    spans = [dataquery.file_time_range(f) for f in files]
    transit = 0.5 * (spans[0][0] + spans[0][1])
    monkeypatch.setattr(dataquery, "source_transit", lambda source, after: transit)
    # A window that covers only the first file
    width_h = 0.5 * (spans[0][1] - spans[0][0]) / 3600 + 1e-6
    monkeypatch.setattr(dataquery, "source_transits", lambda source, t0, t1: [transit])
    assert (
        _query(
            acquisition=name, data_root=str(root), source="TAU_A", source_window=width_h
        )
        == files[:1]
    )
    # The synthetic acquisition is a few minutes long: allow any coverage
    assert (
        _query(
            acquisition=name,
            data_root=str(root),
            source="TAU_A",
            source_window=24.0,
            min_window=0.0,
        )
        == files
    )


# Nights: two synthetic acquisitions, the first spanning two transits
# ----------------------------------------------------------------------

_BASE = 1795996800.0  # 2026-11-30 00:00 UTC
_TRANSITS = [_BASE + 6 * 3600.0, _BASE + 30 * 3600.0, _BASE + 54 * 3600.0]


@pytest.fixture
def nights(tmp_path_factory, monkeypatch):
    """Acquisition A: 3 files of 12 h from 11-30 00:00 (transits 11-30 06:00 and
    12-01 06:00); B: 3 files of 1 h from 12-01 12:00 (no transit). The transit of
    12-02 06:00 is in no acquisition."""
    from xengine_testdata import make_xengine_files

    out = None
    if mpitools.rank0:
        root = tmp_path_factory.mktemp("nights")
        fa, _ = make_xengine_files(root, acquisition="acq_20261130_000000_000000000")
        fb, _ = make_xengine_files(root, acquisition="acq_20261201_120000_000000000")
        out = (str(root), fa, fb)
    root, fa, fb = mpitools.bcast(out, root=0)
    mpitools.barrier()

    spans = {
        f: (_BASE + i * 43200.0, _BASE + (i + 1) * 43200.0 - 10)
        for i, f in enumerate(fa)
    }
    spans.update(
        {
            f: (_BASE + 36 * 3600.0 + i * 3600.0, _BASE + 37 * 3600.0 + i * 3600.0 - 10)
            for i, f in enumerate(fb)
        }
    )
    monkeypatch.setattr(dataquery, "file_time_range", lambda f: spans[f])
    monkeypatch.setattr(
        dataquery,
        "source_transit",
        lambda source, after: next(t for t in _TRANSITS if t >= after),
    )
    monkeypatch.setattr(
        dataquery,
        "source_transits",
        lambda source, t0, t1: [t for t in _TRANSITS if t0 <= t <= t1],
    )
    return root, fa, fb


def test_find_transit_nights(nights):
    root, fa, _ = nights
    first = dataquery.find_transit("TAU_A", night="2026-11-30", data_root=root)
    assert first["acquisition"] == "acq_20261130_000000_000000000"
    assert first["transit"] == _TRANSITS[0]
    assert first["files"] == fa[:1]
    assert first["transits"] == _TRANSITS[:2]
    assert first["before"] == pytest.approx(3.55) and first["after"] == pytest.approx(
        3.55
    )

    # The second night of the same acquisition, given as a date

    second = dataquery.find_transit(
        "TAU_A", night=datetime.date(2026, 12, 1), data_root=root
    )
    assert second["acquisition"] == first["acquisition"]
    assert second["transit"] == _TRANSITS[1]
    assert second["files"] == fa[2:]

    # Without a night: the first transit of the data
    assert dataquery.find_transit("TAU_A", "acq_*", data_root=root)["files"] == fa[:1]

    with pytest.raises(RuntimeError, match="No acquisition holds"):
        dataquery.find_transit("TAU_A", night="2026-12-02", data_root=root)


def test_query_night(nights):
    root, fa, _ = nights
    assert _query(night="2026-12-01", source="TAU_A", data_root=root) == fa[2:]
    # A window longer than the data before the transit is cut at the start of the
    # acquisition; it must still cover `min_window`
    assert (
        _query(night="2026-11-30", source="TAU_A", source_window=10.0, data_root=root)
        == fa[:2]
    )
    with pytest.raises(RuntimeError, match="Less than 6.5 h"):
        _query(
            night="2026-11-30",
            source="TAU_A",
            source_window=10.0,
            min_window=6.5,
            data_root=root,
        )
    with pytest.raises(ValueError, match="needs `source`"):
        _query(night="2026-11-30", data_root=root)
    with pytest.raises(ValueError, match="Give `acquisition`"):
        _query(source="TAU_A", data_root=root)
    # An unquoted YAML date would break saving the config in the output history
    with pytest.raises(ValueError, match="Quote `night`"):
        _query(night=datetime.date(2026, 11, 30), source="TAU_A", data_root=root)


# QueryInputs
# -----------


def _feedmask(path, time, bad=None, good=None):
    lines = [f"- start: {time - 10.0}\n  acquisition: test\n"]
    lines.append(
        "  bad_inputs: {"
        + ", ".join(f"{k}: {v}" for k, v in (bad or {}).items())
        + "}\n"
    )
    if good:
        lines.append(
            "  good_inputs: {" + ", ".join(f"{k}: {v}" for k, v in good.items()) + "}\n"
        )
    path.write_text("".join(lines))
    return str(path)


def _inputs(ts, **params):
    task = QueryInputs()
    task.read_config(params)
    return task.process(ts)


def _shared_path(mpi_tmp_path, name):
    return mpi_tmp_path / name


def test_inputs_realtime_and_feedmask(tstream, acq, mpi_tmp_path):
    _, _, truth = acq
    fm = mpi_tmp_path / "feedmask.yaml"
    if mpitools.rank0:
        _feedmask(fm, truth["time"][0], bad={"B3p2": "jitter"})
    mpitools.barrier()
    im = _inputs(tstream, feedmask_file=str(fm), layout_check="off")
    assert isinstance(im, InputMap)
    labels = list(im.labels)
    assert labels == truth["labels"]
    good = dict(zip(labels, np.asarray(im.good[:])))
    # RFI monitors: not dish inputs (and real-time flagged); B3p2 from the feed mask
    assert good == {
        "B4p1": True,
        "B3p1": True,
        "RFIB4p1": False,
        "B4p2": True,
        "B3p2": False,
        "RFIB4p2": False,
    }
    rt = dict(zip(labels, np.asarray(im.rt_flag_frac[:])))
    assert rt["RFIB4p1"] == 1.0 and rt["B4p1"] == 0.0
    reason = dict(zip(labels, [r.decode() for r in im.reason[:]]))
    assert "feed mask: jitter" in reason["B3p2"] and reason["B4p1"] == ""
    assert np.allclose(im.feed_positions[:], tstream["input_info/feed_positions_m"][:])
    assert list(im.bad_labels) == ["RFIB4p1", "B3p2", "RFIB4p2"]


def test_inputs_realtime_false_positive(acq, mpi_tmp_path):
    _, files, truth = acq
    ts = CHORDTimeStream.from_xengine_files(files)
    row = truth["labels"].index("B4p2")
    _set_input_flags(ts, row, 0.0)
    fm = mpi_tmp_path / "feedmask_good.yaml"
    if mpitools.rank0:
        _feedmask(fm, truth["time"][0])
    mpitools.barrier()
    im = _inputs(ts, feedmask_file=str(fm), layout_check="off")
    assert not im.good[row] and im.rt_bad[row]

    if mpitools.rank0:
        _feedmask(fm, truth["time"][0], good={"B4p2": "sky signal, kept"})
    mpitools.barrier()
    im = _inputs(ts, feedmask_file=str(fm), layout_check="off")
    assert im.good[row] and im.offline_good[row]
    assert "kept" in im.reason[row].decode()


def test_inputs_layout_check(tstream, acq, mpi_tmp_path):
    _, _, truth = acq
    pos = tstream["input_info/feed_positions_m"][:]
    pol = np.where(tstream["input_info/pol"][:] == 0, "X", "Y")
    lay = mpi_tmp_path / "layout.txt"
    fm = mpi_tmp_path / "feedmask_empty.yaml"
    if mpitools.rank0:
        rows = [
            f"{lab} {i} {float(pos[i, 0]) + (0.5 if lab == 'B3p1' else 0.0)!r} {float(pos[i, 1])!r} {float(pos[i, 2])!r} {pol[i]}"
            for i, lab in enumerate(truth["labels"])
            if lab != "B4p2"
        ]
        lay.write_text("# label chan_id ew_m ns_m up_m pol\n" + "\n".join(rows) + "\n")
        _feedmask(fm, truth["time"][0])
    mpitools.barrier()
    with pytest.raises(
        ValueError,
        match=r"not in the reference layout: \['B4p2'\].*B3p1 moved by 0.500 m",
    ):
        _inputs(
            tstream, feedmask_file=str(fm), layout_file=str(lay), layout_check="error"
        )
    im = _inputs(
        tstream, feedmask_file=str(fm), layout_file=str(lay), layout_check="warn"
    )
    assert im.good[truth["labels"].index("B3p1")]


def test_inputs_save_load(tstream, acq, mpi_tmp_path):
    _, _, truth = acq
    fm = mpi_tmp_path / "feedmask_save.yaml"
    if mpitools.rank0:
        _feedmask(fm, truth["time"][0], bad={"B4p1": "dead"})
    mpitools.barrier()
    im = _inputs(tstream, feedmask_file=str(fm), layout_check="off")
    fname = str(mpi_tmp_path / "inputmap.h5")
    im.save(fname)
    back = InputMap.from_file(fname)
    assert list(back.labels) == truth["labels"]
    assert np.array_equal(back.good[:], im.good[:])
    assert back.attrs["feedmask_entry_acquisition"] == "test"
