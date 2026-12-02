"""Tests for chord_pipeline.analysis.badinputs.FlagBadInputs on a synthetic night."""

import numpy as np
import pytest
from caput.util import mpitools

from chord_pipeline.analysis.badinputs import FlagBadInputs
from chord_pipeline.core.container import CHORDTimeStream
from chord_pipeline.core.dataquery import QueryInputs

T0 = 1.7e9
NDISH = 12
NFREQ = 32
NTIME = 600  # 10 s: 100 min, transit in the middle
FREQ0 = 400.0
NSAMP = 1e6
BANDS = [[400.0, 403.1], [403.1, 406.4]]

# The planted bad inputs, and what should be found
DEAD, WEAK, HOT, JITTER, BURST, RT_FP = "A02X", "A03Y", "A05X", "A07Y", "A09X", "A04X"


def _set(dset, full):
    arr = dset[:]
    if hasattr(arr, "local_offset"):
        sl = [slice(None)] * full.ndim
        a = arr.axis
        sl[a] = slice(arr.local_offset[a], arr.local_offset[a] + arr.local_shape[a])
        arr.local_array[:] = full[tuple(sl)]
    else:
        dset[:] = full


def make_night(seed=3):
    rng = np.random.default_rng(seed)
    labels = [f"A{d + 1:02d}{p}" for p in "XY" for d in range(NDISH)]
    n = len(labels)
    inp = np.zeros(n, dtype=[("chan_id", "<u2"), ("correlator_input", "U16")])
    inp["chan_id"] = np.arange(n)
    inp["correlator_input"] = labels
    ia, ib = np.triu_indices(n)
    prod = np.zeros(len(ia), dtype=[("input_a", "<u2"), ("input_b", "<u2")])
    prod["input_a"], prod["input_b"] = ia, ib
    freq = np.zeros(NFREQ, dtype=[("centre", "<f8"), ("width", "<f8")])
    freq["width"] = 0.1953125
    freq["centre"] = FREQ0 + np.arange(NFREQ) * 0.1953125
    time = T0 + 10.0 * np.arange(NTIME)
    rstack = np.zeros(len(ia), dtype=[("stack", "<u4"), ("conjugate", "u1")])
    rstack["stack"] = np.arange(len(ia))
    ts = CHORDTimeStream(
        freq=freq, input=inp, prod=prod, time=time, reverse_map_stack=rstack
    )

    ts.create_index_map("xyz", np.array([b"x", b"y", b"z"]))
    pos = np.zeros((n, 3))
    pos[:, 0] = 6.3 * np.tile(np.arange(NDISH), 2)
    for name, val in (
        ("input_info/pol", np.repeat([0, 1], NDISH)),
        ("input_info/dish_idx", np.tile(np.arange(NDISH), 2)),
        ("input_info/type", np.zeros(n, dtype=int)),
        ("input_info/feed_positions_m", pos),
    ):
        ts.add_dataset(name)
        ts[name][:] = val
    ts.add_dataset("flags/valid_fpga_count")
    _set(ts["flags/valid_fpga_count"], np.full((NFREQ, NTIME), NSAMP))
    ts.add_dataset("flags/frac_lost")
    _set(ts["flags/frac_lost"], np.zeros((NFREQ, NTIME)))
    flags = np.ones((n, NTIME), dtype=np.float32)
    flags[labels.index(RT_FP)] = 0.0  # real-time false positive
    flags[labels.index(DEAD)] = 0.0
    _set(ts.input_flags, flags)

    li = {lab: i for i, lab in enumerate(labels)}
    tsys = 1.0 + 0.2 * rng.uniform(-1, 1, n)
    s = 0.02 * (1.0 + 0.1 * rng.uniform(-1, 1, n))
    tsys[li[DEAD]], s[li[DEAD]] = 0.002, 0.0
    s[li[WEAK]] *= 0.1
    tsys[li[HOT]] *= 5.0
    dt = (time - time[NTIME // 2]) / 60.0
    src = np.exp(-0.5 * (dt / 4.0) ** 2)
    jit = np.full(n, 5e-4)
    jit[li[JITTER]] = 1e-2
    gain_t = 1.0 + jit[:, None] * rng.standard_normal((n, NTIME))
    burst = np.zeros(NTIME)
    for t0 in (100, 250, 420, 520):
        burst[t0 : t0 + 3] = 0.3
    gain_t[li[BURST]] *= 1.0 + burst

    auto = (tsys[:, None] + s[:, None] * src[None, :]) * gain_t  # input, time
    auto = np.broadcast_to(auto, (NFREQ, n, NTIME))
    phase = np.exp(2j * np.pi * rng.uniform(size=(1, len(ia), 1)))
    vis = np.sqrt(s[ia] * s[ib])[None, :, None] * src[None, None, :] * phase
    vis = vis + 1e-4 * (
        rng.standard_normal((NFREQ, len(ia), NTIME))
        + 1j * rng.standard_normal((NFREQ, len(ia), NTIME))
    )
    vis[:, ia == ib] = auto[:, ia[ia == ib]]
    _set(ts.vis, vis.astype(np.complex64))
    w = NSAMP / (auto[:, ia] * auto[:, ib])
    _set(ts.weight, w.astype(np.float32))
    return ts, labels, time[NTIME // 2]


@pytest.fixture(scope="module")
def night():
    return make_night()


def _run(ts, ttr, **params):
    q = QueryInputs()
    q.read_config({"use_feedmask": False, "layout_check": "off"})
    im = q.process(ts)
    task = FlagBadInputs()
    conf = dict(
        transit_time=float(ttr),
        bands=BANDS,
        nblock=1,
        off_window=[30.0, 45.0],
        quiet_window=20.0,
    )
    conf.update(params)
    task.read_config(conf)
    return im, task.process(ts, im)


def test_finds_the_planted_inputs(night):
    ts, labels, ttr = night
    im, out = _run(ts, ttr)
    bad = set(np.array(labels)[np.asarray(out.auto_bad[:])])
    assert bad == {DEAD, WEAK, HOT, JITTER, BURST}
    good = dict(zip(labels, np.asarray(out.good[:])))
    assert not any(good[x] for x in bad)
    # real-time false positive: removed by QueryInputs, kept after the tests
    assert not im.good[labels.index(RT_FP)] and good[RT_FP]
    reason = dict(zip(labels, [r.decode() for r in out.reason[:]]))
    assert "sky response" in reason[DEAD] and "sky response" in reason[WEAK]
    assert (
        "level" in reason[HOT]
        and "jitter" in reason[JITTER]
        and "bursts" in reason[BURST]
    )
    assert "kept" in reason[RT_FP]
    m = np.asarray(out.metrics[:])
    assert m.shape == (len(labels), 10)
    assert mpitools.bcast(m, root=0).tobytes() == m.tobytes()  # same on every rank


def test_rt_mode_or(night):
    ts, labels, ttr = night
    _, out = _run(ts, ttr, rt_mode="or")
    assert not out.good[labels.index(RT_FP)]


def test_feedmask_good_overrides(night, tmp_path_factory):
    ts, labels, ttr = night
    fm = None
    if mpitools.rank0:
        fm = tmp_path_factory.mktemp("fm") / "feedmask.yaml"
        fm.write_text(
            f"- start: {T0 - 10}\n  bad_inputs: {{A11Y: dead}}\n  good_inputs: {{{HOT}: checked}}\n"
        )
        fm = str(fm)
    fm = mpitools.bcast(fm, root=0)
    q = QueryInputs()
    q.read_config({"feedmask_file": fm, "layout_check": "off"})
    im = q.process(ts)
    task = FlagBadInputs()
    task.read_config(
        dict(
            transit_time=float(ttr),
            bands=BANDS,
            nblock=1,
            off_window=[30.0, 45.0],
            quiet_window=20.0,
        )
    )
    out = task.process(ts, im)
    good = dict(zip(labels, np.asarray(out.good[:])))
    assert good[HOT] and not good["A11Y"]
    assert "overridden" in out.reason[labels.index(HOT)].decode()


def test_no_transit_skips_sky(night):
    ts, labels, ttr = night
    _, out = _run(ts, ttr + 1e6)
    bad = set(np.array(labels)[np.asarray(out.auto_bad[:])])
    # without the sky test the weak input passes; the dead one fails on its level
    assert WEAK not in bad and DEAD in bad
