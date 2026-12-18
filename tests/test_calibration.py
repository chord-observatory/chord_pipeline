"""Tests for chord_pipeline.analysis.calibration."""

import numpy as np
import pytest
from chord_util.layout import enu_positions
from draco.analysis.transform import CollateProducts
from draco.core import containers
from draco.util.interferometry import fringestop_phase

from chord_pipeline.analysis.calibration import (
    CorrectFeedHeights,
    FlagAmplitude,
    InterpolateCalibratorAbsorption,
    InterpolateGainFullBand,
    InterpolateGainOverFrequency,
    PerformEigenDecomp,
)
from chord_pipeline.core.container import CHORDTimeStream, TimeEigenDecomp
from chord_pipeline.core.telescope import CHORDPathfinder

NDISH = 8
T0 = 1791355000.0


@pytest.fixture
def tel(tmp_path):
    """Dishes 6.3 m apart east-west, the X and Y feeds of a dish at one position."""
    lines = ["# label chan_id ew_m ns_m pol"]
    for p, pol in enumerate("XY"):
        for d in range(NDISH):
            lines.append(f"A0{d + 1}{pol} {d + 64 * p} {6.3 * d} 0.0 {pol}")
    fname = tmp_path / "layout.txt"
    fname.write_text("\n".join(lines) + "\n")
    return CHORDPathfinder.from_config({"layout_file": str(fname)})


def _set(dset, full):
    """Set a (possibly distributed) dataset from the full array."""
    arr = dset[:]
    if hasattr(arr, "local_offset"):
        sl = [slice(None)] * full.ndim
        sl[arr.axis] = slice(
            arr.local_offset[arr.axis],
            arr.local_offset[arr.axis] + arr.local_shape[arr.axis],
        )
        arr.local_array[:] = full[tuple(sl)]
    else:
        dset[:] = full


def _full(dset):
    arr = dset[:]
    return arr.allgather() if hasattr(arr, "allgather") else np.asarray(arr)


def _labels():
    return [f"A0{d + 1}{p}" for p in "XY" for d in range(NDISH)]


def _gains(seed=0):
    """Complex gains of the X inputs (first half) and the Y inputs."""
    rng = np.random.default_rng(seed)
    ninput = 2 * NDISH
    return rng.uniform(0.5, 1.5, ninput) * np.exp(2j * np.pi * rng.uniform(size=ninput))


def make_point_source_ts(nfreq=4, ntime=6, tsys=50.0, seed=0):
    """Visibilities of a point source, with receiver noise in the autos.

    ``V_ab = g_a g_b^* S`` for two inputs of the same polarisation, zero between
    polarisations, plus ``tsys`` on the autocorrelations: the noise power that a
    rank-one model of the sky does not describe.
    """
    labels = _labels()
    ninput = len(labels)
    inp = np.zeros(ninput, dtype=[("chan_id", "<u2"), ("correlator_input", "U16")])
    inp["chan_id"] = [d + 64 * p for p in range(2) for d in range(NDISH)]
    inp["correlator_input"] = labels
    ia, ib = np.triu_indices(ninput)
    prod = np.zeros(len(ia), dtype=[("input_a", "<u2"), ("input_b", "<u2")])
    prod["input_a"], prod["input_b"] = ia, ib
    rstack = np.zeros(len(ia), dtype=[("stack", "<u4"), ("conjugate", "u1")])
    rstack["stack"] = np.arange(len(ia))
    freq = np.zeros(nfreq, dtype=[("centre", "<f8"), ("width", "<f8")])
    freq["width"] = 3200.0 / 16384
    freq["centre"] = 600.0 + np.arange(nfreq) * freq["width"]
    ts = CHORDTimeStream(
        freq=freq,
        input=inp,
        prod=prod,
        time=T0 + 10.0 * np.arange(ntime),
        reverse_map_stack=rstack,
    )
    ts.input_flags[:] = 1

    g = _gains(seed)
    pol = np.repeat([0, 1], NDISH)
    flux = np.array([1.0, 0.6])  # X and Y differ so the eigenvalues are distinct
    vis = g[ia] * g[ib].conj() * (pol[ia] == pol[ib]) * flux[pol[ia]]
    vis = vis + tsys * (ia == ib)
    vis = np.broadcast_to(vis[None, :, None], (nfreq, len(ia), ntime)).copy()
    _set(ts.vis, vis.astype(np.complex64))
    _set(ts.weight, np.ones(vis.shape, dtype=np.float32))
    return ts, g


def test_eigendecomp_recovers_the_gains(tel):
    ts, g = make_point_source_ts()
    task = PerformEigenDecomp()
    # Mask the products within a dish (autos and X-Y of one dish), as for CHORD
    task.read_config(
        {"mask_type": "baseline", "mask_threshold": 0.5, "niter": 20, "rank": 2}
    )
    task.setup(tel)
    eigen = task.process(ts)

    assert isinstance(eigen, TimeEigenDecomp)
    evec = _full(eigen.evec)
    evalue = _full(eigen.eval)

    # The two largest eigenvalues: X (flux 1) then Y (flux 0.6)
    gx = np.where(np.arange(2 * NDISH) < NDISH, g, 0)
    gy = np.where(np.arange(2 * NDISH) >= NDISH, g, 0)
    for k, gp in enumerate([gx, gy]):
        v = evec[:, k]  # (freq, input, time)
        overlap = np.abs(np.einsum("fit,i->ft", v.conj(), gp)) / np.linalg.norm(gp)
        np.testing.assert_allclose(overlap, 1.0, atol=1e-4)
        np.testing.assert_allclose(
            evalue[:, k], np.sum(np.abs(gp) ** 2) * [1.0, 0.6][k], rtol=1e-3
        )


def test_eigendecomp_without_mask_is_biased_by_the_autos(tel):
    """Without masking, the receiver noise of the autos changes the eigenvalues."""
    ts, g = make_point_source_ts()
    task = PerformEigenDecomp()
    task.read_config({"mask_type": "baseline", "mask_threshold": 0.0, "niter": 0})
    task.setup(tel)
    evalue = _full(task.process(ts).eval)
    gx = g[:NDISH]
    assert np.all(evalue[:, 0] > np.sum(np.abs(gx) ** 2) + 10.0)


def _static_gain(nfreq=64, seed=1):
    labels = _labels()
    ninput = len(labels)
    inp = np.zeros(ninput, dtype=[("chan_id", "<u2"), ("correlator_input", "U16")])
    inp["chan_id"] = [d + 64 * p for p in range(2) for d in range(NDISH)]
    inp["correlator_input"] = labels
    freq = np.zeros(nfreq, dtype=[("centre", "<f8"), ("width", "<f8")])
    freq["width"] = 3200.0 / 16384
    freq["centre"] = 600.0 + np.arange(nfreq) * 1.0
    gain = containers.StaticGainData(freq=freq, input=inp)
    gain.add_dataset("weight")
    rng = np.random.default_rng(seed)
    gfull = (1.0 + 0.01 * rng.standard_normal((nfreq, ninput))) * np.exp(
        1j * freq["centre"][:, None] / 50.0
    )
    return gain, gfull


def test_flag_amplitude_flags_an_outlier(tel):
    gain, gfull = _static_gain()
    gfull[10, 3] *= 30.0  # an outlier amplitude
    _set(gain.gain, gfull.astype(np.complex64))
    _set(gain.weight, np.ones(gfull.shape, dtype=np.float32))

    task = FlagAmplitude()
    task.read_config({})
    task.setup(tel)
    out = task.process(gain)

    w = _full(out.weight)
    assert w[10, 3] == 0
    assert (w > 0).mean() > 0.95


def test_interpolate_gain_over_frequency(tel):
    gain, gfull = _static_gain()
    _set(gain.gain, gfull.astype(np.complex64))
    weight = np.full(gfull.shape, 1e4, dtype=np.float32)
    weight[30:33] = 0.0
    _set(gain.weight, weight)

    task = InterpolateGainOverFrequency()
    task.read_config({"interp_scale": 10.0})
    out = task.process(gain)

    g = _full(out.gain)
    w = _full(out.weight)
    np.testing.assert_array_equal(g[:30], gfull[:30].astype(np.complex64))
    np.testing.assert_allclose(g[30:33], gfull[30:33], atol=0.05)
    assert (w[30:33] > 0).all()


# Tau A transit of 2026-11-06 (from the gains of acq_20261106_022138_583192542)
TAU_A_TRANSIT_1106 = 1793961119.885664


def _hi_band_gain(absorb=1.06, seed=2):
    """Smooth gains on the CHORD channels 1405.9-1435.0 MHz, the absorbed channels
    of Tau A (1420.312 and 1420.508 MHz on 11-06) too high by `absorb`, and one
    channel flagged (weight 0)."""
    labels = _labels()
    ninput = len(labels)
    inp = np.zeros(ninput, dtype=[("chan_id", "<u2"), ("correlator_input", "U16")])
    inp["chan_id"] = [d + 64 * p for p in range(2) for d in range(NDISH)]
    inp["correlator_input"] = labels
    chan = np.arange(5590, 5740 + 1 + 9)
    freq = np.zeros(len(chan), dtype=[("centre", "<f8"), ("width", "<f8")])
    freq["width"] = 0.1953125
    freq["centre"] = 300.0 + 0.1953125 * chan
    gain = containers.StaticGainData(freq=freq, input=inp)
    gain.add_dataset("weight")
    gain.attrs["source_name"] = "TAU_A"
    gain.attrs["transit_time"] = TAU_A_TRANSIT_1106

    rng = np.random.default_rng(seed)
    f = freq["centre"]
    amp = rng.uniform(0.8, 1.2, ninput)
    slope = rng.uniform(-0.1, 0.1, ninput)
    truth = (amp * (1.0 + slope * (f[:, None] - 1420.0) / 20.0)) * np.exp(
        1j * (f[:, None] / 40.0 + rng.uniform(0, 2 * np.pi, ninput))
    )
    measured = truth.copy()
    hi = np.isin(np.round(f, 3), [1420.312, 1420.508])
    measured[hi] *= absorb
    weight = np.full(truth.shape, 1e6)
    flagged = np.argmin(np.abs(f - 1410.0))
    weight[flagged] = 0.0
    weight[hi, 3] = 0.0  # also flagged in one input (e.g. by FlagAmplitude)
    _set(gain.gain, measured.astype(np.complex64))
    _set(gain.weight, weight.astype(np.float32))
    return gain, truth, hi, flagged


def test_interpolate_calibrator_absorption():
    gain, truth, hi, flagged = _hi_band_gain()
    task = InterpolateCalibratorAbsorption()
    task.read_config({})
    out = task.process(gain)

    g, w = _full(out.gain), _full(out.weight)
    np.testing.assert_allclose(out.attrs["absorption_freq"], [1420.3125, 1420.5078125])
    # Tau A on 11-06: LSR correction +7.0 km/s, v_LSR -20..+20 km/s from chord_util
    assert abs(out.attrs["absorption_v_corr"] - 7.0) < 0.1
    np.testing.assert_allclose(out.attrs["absorption_v_lsr_range"], [-20.0, 20.0])
    # The absorbed channels are corrected, in every input
    np.testing.assert_allclose(np.abs(g[hi] / truth[hi]), 1.0, atol=0.005)
    assert (w[hi] > 0).all()
    # The other flagged channel stays flagged, the rest is unchanged
    assert (w[flagged] == 0).all()
    keep = ~hi
    keep[flagged] = False
    np.testing.assert_array_equal(g[keep], _full(gain.gain)[keep])


def test_interpolate_calibrator_absorption_fit_window():
    gain, truth, hi, _ = _hi_band_gain()
    task = InterpolateCalibratorAbsorption()
    task.read_config({"fit_window": 5.0, "source": "TAU_A"})
    g = _full(task.process(gain).gain)
    np.testing.assert_allclose(np.abs(g[hi] / truth[hi]), 1.0, atol=0.005)


def test_interpolate_calibrator_absorption_unknown_source():
    gain, *_ = _hi_band_gain()
    gain.attrs["source_name"] = "VIR_A"
    task = InterpolateCalibratorAbsorption()
    task.read_config({})
    with pytest.raises(ValueError, match="Give v_lsr_range"):
        task.process(gain)


def test_interpolate_calibrator_absorption_explicit_range():
    # A range given in the config replaces the table; a narrow one at the velocity of
    # the gas in 1420.508 MHz selects only that channel
    gain, truth, hi, _ = _hi_band_gain()
    task = InterpolateCalibratorAbsorption()
    task.read_config({"v_lsr_range": [-5.0, 0.0]})
    out = task.process(gain)
    np.testing.assert_allclose(out.attrs["absorption_freq"], [1420.5078125])


# InterpolateGainFullBand


def _band_gain(seed=3):
    """Gains on the X-engine channels 600-1000 MHz: smooth bandpass x 3 % ripple x a
    delay per input; a few gaps (1 channel, 5 MHz, 60 MHz) in every input but the
    last, which has no measured gain."""
    labels = _labels()
    ninput = len(labels)
    inp = np.zeros(ninput, dtype=[("chan_id", "<u2"), ("correlator_input", "U16")])
    inp["chan_id"] = [d + 64 * p for p in range(2) for d in range(NDISH)]
    inp["correlator_input"] = labels
    chan = np.arange(1536, 3585)
    freq = np.zeros(len(chan), dtype=[("centre", "<f8"), ("width", "<f8")])
    freq["width"] = 0.1953125
    freq["centre"] = 300.0 + 0.1953125 * chan
    gain = containers.StaticGainData(freq=freq, input=inp)
    gain.add_dataset("weight")

    rng = np.random.default_rng(seed)
    f = freq["centre"][:, None]
    tau = rng.uniform(-0.004, 0.004, ninput)  # us
    truth = (
        rng.uniform(40, 60, ninput)
        * (1 + 0.2 * ((f - 800) / 200) ** 2)
        * (1 + 0.03 * np.sin(2 * np.pi * f / 25.0 + rng.uniform(0, 6, ninput)))
        * np.exp(2j * np.pi * f * tau)
    )
    measured = truth * (1 + 1e-4 * rng.standard_normal(truth.shape))
    gaps = {
        "1 channel": np.arange(len(chan)) == 700,
        "5 MHz": (freq["centre"] >= 760) & (freq["centre"] < 765),
        "60 MHz": (freq["centre"] >= 850) & (freq["centre"] < 910),
    }
    weight = np.full(truth.shape, 1e4)
    for m in gaps.values():
        weight[m] = 0.0
    weight[:, -1] = 0.0
    _set(gain.gain, measured)
    _set(gain.weight, weight)
    return gain, truth, measured, weight, gaps


@pytest.mark.parametrize("in_place", [False, True])
def test_interpolate_gain_full_band(in_place):
    gain, truth, measured, weight, gaps = _band_gain()
    task = InterpolateGainFullBand()
    task.read_config({"in_place": in_place})
    out = task.process(gain)
    assert type(out) is containers.StaticGainData
    assert (out is gain) == in_place

    g, w = _full(out.gain), _full(out.weight)
    good = weight > 0
    # Measured gains and their weights unchanged; the input without gains untouched
    np.testing.assert_array_equal(g[good], measured[good])
    np.testing.assert_array_equal(w[good], weight[good])
    np.testing.assert_array_equal(g[:, -1], measured[:, -1])
    assert (w[:, -1] == 0).all()
    # The gaps are filled, with a weight; the wide gap stays at the level of the edges
    for name, m in gaps.items():
        e = g[m, :-1] / truth[m, :-1]
        tol = 0.07 if name == "60 MHz" else 0.01
        assert np.abs(np.abs(e) - 1).max() < tol, name
        assert np.abs(np.angle(e)).max() < tol, name
        assert (np.isfinite(w[m, :-1]) & (w[m, :-1] > 0)).all(), name


def test_interpolate_gain_full_band_after_absorption():
    # Runs after the interpolation over Tau A's HI absorption; the HI channels keep
    # the gains from there and the other flagged channel is filled
    gain, truth, hi, flagged = _hi_band_gain()
    absorbed = InterpolateCalibratorAbsorption()
    absorbed.read_config({})
    before = absorbed.process(gain)
    g_hi = _full(before.gain)[hi]
    task = InterpolateGainFullBand()
    task.read_config({"min_valid": 10})
    out = task.process(before)
    np.testing.assert_array_equal(_full(out.gain)[hi], g_hi)
    assert (_full(out.weight) > 0).all()


@pytest.fixture
def tilted_tel(tmp_path):
    """Two rows of dishes on a grid tilted like the pathfinder's."""
    x = np.array([0.99997434, -0.00003754, -0.00716332])
    y = np.array([0.0000654, 0.99999243, 0.00388963])
    grid = np.array([[6.3 * (d % 4), 8.5 * (d // 4), 0.0] for d in range(NDISH)])
    enu = enu_positions(grid, [x, y, np.cross(x, y)])
    lines = ["# label chan_id ew_m ns_m up_m pol x_m y_m"]
    for p, pol in enumerate("XY"):
        for d in range(NDISH):
            ew, ns, up = enu[d]
            lines.append(
                f"A0{d + 1}{pol} {d + 64 * p} {ew} {ns} {up} {pol} {grid[d, 0]} {grid[d, 1]}"
            )
    fname = tmp_path / "layout_tilted.txt"
    fname.write_text("\n".join(lines) + "\n")
    return CHORDPathfinder.from_config(
        {"layout_file": str(fname), "dec_pointing": 22.0, "channel_range": [5700, 5704]}
    )


def _source_on_the_meridian(tel, dec, heights):
    """Calibrated visibilities of a 1 Jy source, of the array with or without heights."""
    ts, _ = make_point_source_ts()
    ts.index_map["freq"]["centre"][:] = tel.frequencies
    ia, ib = ts.prodstack["input_a"], ts.prodstack["input_b"]
    level = np.column_stack([tel.feedpositions, np.zeros(tel.nfeed)])
    pos = tel.feedpositions_enu if heights else level
    uvw = (pos[ia] - pos[ib]).T[:, None] * tel.frequencies[:, None] / 299.792458
    vis = fringestop_phase(0.0, np.radians(tel.latitude), np.radians(dec), *uvw).conj()
    _set(ts.vis, np.repeat(vis[:, :, None], len(ts.time), axis=2).astype(np.complex64))
    return ts


@pytest.mark.parametrize("stacked", [False, True])
def test_feed_heights_are_removed(tilted_tel, stacked):
    task = CorrectFeedHeights()
    task.setup(tilted_tel)

    def prepare(heights, dec=22.0):
        ts = _source_on_the_meridian(tilted_tel, dec, heights)
        if not stacked:
            return ts
        collate = CollateProducts()
        collate.setup(tilted_tel)
        return collate.process(ts)

    tilted, level = prepare(True), _full(prepare(False).vis)
    assert np.abs(_full(tilted.vis) - level).max() > 0.5
    out = task.process(tilted)
    # The pointing of the telescope is the default direction
    assert out.attrs["feed_height_dec"] == pytest.approx(22.0)
    assert np.allclose(_full(out.vis), level, atol=1e-4)

    # 3 deg from the pointing the phase left is small: within 1 arcmin on the sky
    out = task.process(prepare(True, dec=25.0))
    left = np.angle(_full(out.vis) / _full(prepare(False, dec=25.0).vis))
    prod = out.prodstack
    length = tilted_tel.feedpositions[prod["input_a"]]
    length = np.linalg.norm(length - tilted_tel.feedpositions[prod["input_b"]], axis=1)
    arcmin = 2 * np.pi * np.radians(1 / 60) * tilted_tel.frequencies / 299.792458
    assert np.all(np.abs(left) <= arcmin[:, None, None] * length[:, None] + 1e-4)

    with pytest.raises(ValueError, match="already corrected"):
        task.process(out)
