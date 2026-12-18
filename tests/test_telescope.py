"""Tests for the pathfinder telescope."""

import numpy as np
import pytest
from caput import config, pipeline
from caput.pipeline import tasklib
from caput.util import mpitools
from chord_util import layout as chord_layout
from draco.analysis.ringmapmaker import find_grid_indices

from chord_pipeline.core.container import CHORDTimeStream
from chord_pipeline.core.dataquery import QueryInputs
from chord_pipeline.core.telescope import CHORDPathfinder, TelescopeFromData


@pytest.fixture
def layout_file(tmp_path):
    path = tmp_path / "layout.txt"
    path.write_text(
        "# label chan_id ew_m ns_m pol\n"
        "A01X 0 0.0 0.0 X\n"
        "A02X 1 6.300156854906823 0.0 X\n"
        "A01Y 2 0.0 0.0 Y\n"
        "A02Y 3 6.300156854906823 0.0 Y\n"
    )
    return str(path)


@pytest.fixture(scope="module")
def tstream(acq):
    _, files, _ = acq
    return CHORDTimeStream.from_xengine_files(files)


def test_telescope_from_layout(layout_file):
    tel = CHORDPathfinder.from_config(
        {"layout_file": layout_file, "bad_inputs": ["A02Y"], "dec_pointing": 22.0}
    )
    assert tel.nfeed == 4
    assert tel.feedpositions[1, 0] == 6.300156854906823
    assert list(tel.polarisation) == ["X", "X", "Y", "Y"]
    assert list(tel.input_index["correlator_input"]) == ["A01X", "A02X", "A01Y", "A02Y"]
    assert not hasattr(tel, "cylinder_width")
    assert (
        tel.feedmask[3, 3] == 0 and tel.feedmask[0, 0] == 1 and tel.feedmask[0, 3] == 0
    )
    assert tel.elevation_pointing_offset == pytest.approx(22.0 - tel.latitude)


def test_channels_are_the_xengine_channels(layout_file):
    tel = CHORDPathfinder.from_config({"layout_file": layout_file})
    assert len(tel.frequencies) == 6145
    assert np.array_equal(tel.frequencies, 300.0 + 0.1953125 * np.arange(6145))
    # channel_range uses the channel indices of the data
    sub = CHORDPathfinder.from_config(
        {"layout_file": layout_file, "channel_range": [384, 768]}
    )
    assert np.array_equal(sub.frequencies, 300.0 + 0.1953125 * np.arange(384, 768))


def test_the_pathfinder_is_a_regular_grid():
    """The grid of the ring map, with the tilted layout of chord_util."""
    tel = CHORDPathfinder.from_config({"channel_range": [0, 1]})
    assert np.ptp(tel.feedpositions_enu[:, 2]) > 0.1
    xind, yind, dx, dy = find_grid_indices(tel.baselines)
    assert (np.abs(xind).max(), np.abs(yind).max()) == (7, 7)
    assert (dx, dy) == pytest.approx((6.300157, 8.500058), abs=1e-6)
    # As many redundant baselines as a level grid: co-pol, XY and YX of the 8 x 8 dishes
    assert len(tel.baselines) == 451


def test_layout_with_heights_needs_the_grid(tmp_path):
    path = tmp_path / "layout.txt"
    path.write_text(
        "# label chan_id ew_m ns_m up_m pol\nA01X 0 0.0 0.0 0.0 X\nA02X 1 6.3 0.0 -0.05 X\n"
    )
    with pytest.raises(ValueError, match="positions on the grid"):
        CHORDPathfinder.from_config({"layout_file": str(path)})


def _inputmap(ts, fm):
    task = QueryInputs()
    task.read_config({"feedmask_file": str(fm), "layout_check": "off"})
    return task.process(ts)


def test_from_data(tstream, acq, mpi_tmp_path):
    _, _, truth = acq
    fm = mpi_tmp_path / "feedmask_tel.yaml"
    if mpitools.rank0:
        fm.write_text(
            f"- start: {truth['time'][0] - 10.0}\n  bad_inputs: {{B3p2: dead}}\n"
        )
    mpitools.barrier()
    im = _inputmap(tstream, fm)

    tel = CHORDPathfinder.from_data(tstream, im)
    assert np.array_equal(tel.frequencies, tstream.freq)
    assert list(tel.input_index["correlator_input"]) == truth["labels"]
    assert sorted(tel.bad_inputs) == ["B3p2", "RFIB4p1", "RFIB4p2"]
    pos = tstream["input_info/feed_positions_m"][:]
    assert np.allclose(tel.feedpositions, pos[:, :2])
    assert np.allclose(tel.feedpositions_enu, pos)
    # A grid that is not level: x axis down to the east
    tilt = np.radians(0.41)
    orientation = np.array(
        [[np.cos(tilt), 0, -np.sin(tilt)], [0, 1, 0], [np.sin(tilt), 0, np.cos(tilt)]]
    )
    tstream.attrs["grid_orientation"] = orientation
    try:
        tilted = CHORDPathfinder.from_data(tstream, im)
    finally:
        del tstream.attrs["grid_orientation"]
    assert np.allclose(tilted.feedpositions_enu, pos @ orientation)
    assert np.allclose(tilted.feedpositions, pos[:, :2])
    dec = chord_layout.pointing_dec(tstream.attrs)
    assert tel.elevation_pointing_offset == pytest.approx(dec - tel.latitude)
    i = truth["labels"].index("B3p2")
    assert tel.feedmask[i, i] == 0 and tel.feedmask[0, 0] == 1

    # Explicit configuration overrides the data
    tel2 = CHORDPathfinder.from_data(tstream, im, bad_inputs=[], dec_pointing=10.0)
    assert tel2.bad_inputs == []
    assert tel2.elevation_pointing_offset == pytest.approx(10.0 - tel2.latitude)

    other = im.copy()
    other.index_map["input"]["correlator_input"] = other.index_map["input"][
        "correlator_input"
    ][::-1]
    with pytest.raises(ValueError, match="inputs differ"):
        CHORDPathfinder.from_data(tstream, other)


class RecordTelescope(tasklib.base.MPILoggedTask):
    """Test task: needs the telescope in setup, records what it got."""

    seen = []
    dummy = config.Property(proptype=str, default="")

    def setup(self, tel):
        RecordTelescope.seen.append(tel)

    def next(self, data):
        return None


def test_telescope_task_in_pipeline(acq, mpi_tmp_path):
    """TelescopeFromData feeds the setup of a later task (`requires`)."""
    root, files, truth = acq
    name = files[0].rsplit("/", 2)[1]
    fm = mpi_tmp_path / "feedmask_pipe.yaml"
    if mpitools.rank0:
        fm.write_text(
            f"- start: {truth['time'][0] - 10.0}\n  bad_inputs: {{B4p1: dead}}\n"
        )
    mpitools.barrier()
    conf = f"""
pipeline:
  tasks:
    - type: chord_pipeline.core.dataquery.QueryAcquisitions
      out: files
      params:
        acquisition: {name}
        data_root: {root}
    - type: chord_pipeline.core.io.LoadCorrDataFiles
      requires: files
      out: tstream
    - type: chord_pipeline.core.dataquery.QueryInputs
      in: tstream
      out: inputmap
      params:
        feedmask_file: {fm}
        layout_check: "off"
        save: true
        output_name: "{mpi_tmp_path}/inputmap_{{tag}}.h5"
    - type: chord_pipeline.core.telescope.TelescopeFromData
      in: [tstream, inputmap]
      out: tel
    - type: chord_pipeline.analysis.inputs.SelectGoodInputs
      in: [tstream, inputmap]
      out: tstream_good
    - type: test_telescope.RecordTelescope
      requires: tel
      in: tstream_good
"""
    RecordTelescope.seen.clear()
    pipeline.Manager.from_yaml_str(conf).run()
    assert len(RecordTelescope.seen) == 1
    tel = RecordTelescope.seen[0]
    assert isinstance(tel, CHORDPathfinder)
    assert sorted(tel.bad_inputs) == ["B4p1", "RFIB4p1", "RFIB4p2"]
    assert len(tel.frequencies) == len(truth["freq"])
    assert (mpi_tmp_path / f"inputmap_{name}.h5").exists()


def test_telescope_task_once(tstream):
    task = TelescopeFromData()
    task.read_config({})
    im = QueryInputs()
    im.read_config({"use_feedmask": False, "layout_check": "off"})
    im = im.process(tstream)
    assert isinstance(task.next(tstream, im), CHORDPathfinder)
    assert task.next(tstream, im) is None
