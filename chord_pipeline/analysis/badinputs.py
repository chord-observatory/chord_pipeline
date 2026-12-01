"""Automatic bad-input tests on the data of a night.

The real-time pipeline flags dead inputs (``input_flags``), but some bad inputs are
alive: no or weak sky response, a level far from the others, jitter or bursts in the
autocorrelation. :class:`FlagBadInputs` finds them with the tests of the night
inspections, run on two blocks of 16 clean contiguous channels in each of five bands:

========== =============================================================== ==========
test       definition                                                      threshold
========== =============================================================== ==========
sky        calibrator coherence |V_ab| / sqrt(V_aa V_bb) at transit minus  < 0.5
           off source, median over co-polar partners on long baselines,
           relative to the median input (median over the blocks)
level      autocorrelation off source / median input of the pol            0.4 - 2.5
level_min  the same, lowest band                                           < 0.2
jitter     MAD of the sample-to-sample changes of ln(auto / median auto),  z > 15
           robust z-score among the live inputs (median over the bands)
burst      peak-to-peak of the same after a 31-sample running median,      > 0.15
           worst block of each band, second-worst band
radiometer measured variance (1 / weight) over V_aa V_bb / N, median over  z > 8
           partners, robust z-score
========== =============================================================== ==========

The thresholds reproduce the inspected feed masks of four pathfinder nights (10-25,
10-29, 11-01, 11-06 of 2026): every inspected input of the last three is found, and
two inputs flagged by the real-time pipeline but healthy are kept (C02X, G02X on
10-29). By default the real-time flags do not decide (``rt_mode: data``): an input
they flag is removed only if it fails a test.
"""

from __future__ import annotations

import numpy as np
from caput import config, mpiarray
from caput.pipeline import tasklib
from chord_util import rfi as crfi
from scipy.ndimage import median_filter

from ..core.container import INPUT_TYPE_DISH, INPUTMAP_METRICS, InputMap

#: Names of the per-input metrics, in the order of InputMap ``metrics``
METRICS = INPUTMAP_METRICS

MAD_TO_RMS = 1.4826


def _robust_z(x, ref):
    m = np.nanmedian(x[ref])
    s = MAD_TO_RMS * np.nanmedian(np.abs(x[ref] - m))
    return (x - m) / (s if s > 0 else 1.0)


def _local(dset):
    arr = dset[:]
    return arr.local_array if isinstance(arr, mpiarray.MPIArray) else np.asarray(arr)


class FlagBadInputs(tasklib.base.ContainerTask):
    """Find the bad inputs of a night from its data, and update the input map.

    Takes ``in: [tstream, inputmap]`` (the input map of
    :class:`~chord_pipeline.core.dataquery.QueryInputs`) and returns a copy of the
    input map with the metrics of every input (``metrics``), the inputs that fail a
    test (``auto_bad``) and the new ``good`` and ``reason``. An input is used when it
    is a dish input, is not listed as bad in the feed mask history, and passes the
    tests (or is listed as good there, which overrides the tests).

    Attributes
    ----------
    source : str
        Calibrator for the sky test (flux catalogue name). Default ``TAU_A``.
    transit_time : float, optional
        UNIX time of the transit. Default: the first transit of `source` after the
        start of the data. Without a transit in the data the sky test is skipped.
    bands : list of [float, float]
        Frequency bands [MHz] of the tests.
    nblock, block_size : int
        In each band, `nblock` blocks of `block_size` contiguous channels with no
        statically masked channel (aligned with the 16-channel chunks of the files),
        at 1/3 and 2/3 of the band by default. The metrics are computed per block;
        narrow-band bursts of an input stay visible in a contiguous block.
    on_window, off_window : float, [float, float]
        Minutes from the transit: on source ``|dt| <= on_window``, off source
        ``off_window[0] <= |dt| <= off_window[1]``.
    quiet_window : float
        Minutes from the transit beyond which the levels and the radiometer test are
        measured.
    min_baseline : float
        Shortest baseline [m] in the sky test.
    frac_lost_max : float
        Samples with more lost data are not used.
    sky_min, level_range, level_min, z_stab_max, burst_max, z_rad_max
        Thresholds (see the module documentation).
    rt_mode : str
        "data" (default): the real-time flags do not decide. "or": an input is also
        removed when the real-time pipeline flags it (``rt_bad`` of the input map).
    """

    source = config.Property(proptype=str, default="TAU_A")
    transit_time = config.Property(proptype=float, default=None)
    bands = config.Property(
        proptype=list,
        default=[[400, 470], [620, 700], [850, 950], [1000, 1100], [1300, 1400]],
    )
    nblock = config.Property(proptype=int, default=2)
    block_size = config.Property(proptype=int, default=16)
    on_window = config.Property(proptype=float, default=10.0)
    off_window = config.Property(proptype=list, default=[60.0, 90.0])
    quiet_window = config.Property(proptype=float, default=30.0)
    min_baseline = config.Property(proptype=float, default=15.0)
    frac_lost_max = config.Property(proptype=float, default=0.1)

    sky_min = config.Property(proptype=float, default=0.5)
    level_range = config.Property(proptype=list, default=[0.4, 2.5])
    level_min = config.Property(proptype=float, default=0.2)
    z_stab_max = config.Property(proptype=float, default=15.0)
    burst_max = config.Property(proptype=float, default=0.15)
    z_rad_max = config.Property(proptype=float, default=8.0)
    rt_mode = config.enum(["data", "or"], default="data")

    def process(self, ts, inputmap):
        """Run the tests.

        Parameters
        ----------
        ts : CHORDTimeStream
            Unstacked timestream, distributed over frequency.
        inputmap : InputMap
            Input map of `ts`.

        Returns
        -------
        out : InputMap
            Copy of `inputmap` with the tests applied.
        """
        labels = inputmap.labels
        if len(labels) != len(ts.input):
            raise ValueError("The input map is not that of these data.")
        ts.redistribute("freq")

        time = np.asarray(ts.time, dtype=np.float64)
        ttr = self._transit(time)
        dt = (time - ttr) / 60.0 if ttr is not None else np.full(len(time), np.inf)

        freq = np.asarray(ts.freq, dtype=np.float64)
        sel, group_of, block_band = self._channels(freq)

        # Reductions of the selected channels held by this rank
        vis = ts.vis[:]
        f0, nf = vis.local_offset[0], vis.local_shape[0]
        local = [(k, c) for k, c in enumerate(sel) if f0 <= c < f0 + nf]
        red = [self._reduce(ts, c - f0, dt) for _, c in local]
        gathered = ts.comm.gather([(k, r) for (k, _), r in zip(local, red)], root=0)

        result = None
        if ts.comm.rank == 0:
            per_chan = dict(kv for part in gathered for kv in part)
            result = self._metrics(per_chan, group_of, block_band, inputmap, ts, dt)
        metrics, auto_bad, why = ts.comm.bcast(result, root=0)

        return self._update(inputmap, metrics, auto_bad, why, ttr)

    # -- steps --

    def _transit(self, time):
        if self.transit_time is not None:
            ttr = float(self.transit_time)
        else:
            from ..core.dataquery import source_transit

            ttr = source_transit(self.source, time[0] - 6 * 3600.0)
            if ttr < time[0]:
                ttr = source_transit(self.source, time[0])
        if not (time[0] <= ttr <= time[-1]):
            self.log.warning(f"No {self.source} transit in the data: sky test skipped.")
            return None
        return ttr

    def _channels(self, freq):
        """Channels of the blocks, the block of each channel, the band of each block."""
        static = crfi.frequency_mask(freq)
        nb = self.block_size
        sel, group_of, block_band = [], [], []
        for k, (lo, hi) in enumerate(self.bands):
            starts = [
                b
                for b in range(0, len(freq) - nb + 1, nb)
                if freq[b] >= lo
                and freq[b + nb - 1] < hi
                and not static[b : b + nb].any()
            ]
            if not starts:
                continue
            picks = sorted(
                {
                    starts[(j + 1) * len(starts) // (self.nblock + 1)]
                    for j in range(self.nblock)
                }
            )
            for b in picks:
                sel += list(range(b, b + nb))
                group_of += [len(block_band)] * nb
                block_band.append(k)
        if not sel:
            raise ValueError("No clean block of channels in the bands of the tests.")
        self.log.info(
            "Bad-input tests on blocks at "
            + ", ".join(f"{freq[sel[i]]:.1f}" for i in range(0, len(sel), nb))
            + " MHz"
        )
        return np.array(sel), np.array(group_of), np.array(block_band)

    def _reduce(self, ts, fl, dt):
        """Per-channel reductions: auto series, coherence on/off source, radiometer."""
        prod = ts.prod
        ia, ib = prod["input_a"].astype(int), prod["input_b"].astype(int)
        ninput = len(ts.input)
        iauto = np.full(ninput, -1)
        iauto[ia[ia == ib]] = np.flatnonzero(ia == ib)

        v = _local(ts.vis)[fl]
        w = _local(ts.weight)[fl].astype(np.float64)
        miss = np.zeros(v.shape[-1], dtype=bool)
        if "flags/frac_lost" in ts:
            miss |= _local(ts["flags/frac_lost"])[fl] > self.frac_lost_max
        nsamp = None
        if "flags/valid_fpga_count" in ts:
            nsamp = _local(ts["flags/valid_fpga_count"])[fl].astype(np.float64)
            miss |= nsamp == 0

        A = v[iauto].real.astype(np.float64)  # input, time
        A[(w[iauto] == 0) | miss[None, :] | ~(A > 0)] = np.nan
        # Transient RFI: the array-median auto against its 31-sample running median
        m = np.nanmedian(A / np.nanmedian(A, axis=1, keepdims=True), axis=0)
        hp = m - median_filter(np.nan_to_num(m, nan=1.0), size=31)
        s = MAD_TO_RMS * np.nanmedian(np.abs(hp - np.nanmedian(hp)))
        if s > 0:
            A[:, np.abs(hp) > 6 * s] = np.nan

        def coh(tsel):
            tsel = np.flatnonzero(tsel)
            if len(tsel) == 0:
                return np.full(len(ia), np.nan)
            a = A[:, tsel]
            r = np.abs(v[:, tsel]) / np.sqrt(a[ia] * a[ib])
            r[w[:, tsel] == 0] = np.nan
            return np.nanmedian(r, axis=1)

        on = np.abs(dt) <= self.on_window
        off = (np.abs(dt) >= self.off_window[0]) & (np.abs(dt) <= self.off_window[1])
        quiet = np.abs(dt) > self.quiet_window

        rad = np.full(len(ia), np.nan)
        if nsamp is not None:
            q = np.flatnonzero(quiet)[::6]
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = (1.0 / w[:, q]) / (A[ia][:, q] * A[ib][:, q] / nsamp[None, q])
            ratio[(w[:, q] == 0) | (ia == ib)[:, None]] = np.nan
            rad = np.nanmedian(ratio, axis=1)

        return dict(
            auto=A.astype(np.float32), coh_on=coh(on), coh_off=coh(off), rad=rad
        )

    def _metrics(self, per_chan, group_of, block_band, inputmap, ts, dt):
        labels = inputmap.labels
        n = len(labels)
        pol = np.array(
            [p.decode() if isinstance(p, bytes) else str(p) for p in inputmap.pol[:]]
        )
        pos = np.asarray(inputmap.feed_positions[:])[:, :2]
        dish = np.array([lab[:-1] for lab in labels])
        prod = ts.prod
        ia, ib = prod["input_a"].astype(int), prod["input_b"].astype(int)
        bl = np.hypot(*(pos[ia] - pos[ib]).T)
        xdish = dish[ia] != dish[ib]
        copol_long = (pol[ia] == pol[ib]) & xdish & (bl > self.min_baseline)
        quiet = np.abs(dt) > self.quiet_window
        has_sky = np.isfinite(dt).any()

        per = {k: [] for k in ("level", "stab", "burst", "sky", "rad")}
        used_band = []
        for g in range(len(block_band)):
            ks = [k for k in np.flatnonzero(group_of == g) if k in per_chan]
            if not ks:
                continue
            used_band.append(block_band[g])
            lev_ts = np.nanmedian(np.array([per_chan[k]["auto"] for k in ks]), axis=0)
            coh_on = np.nanmedian(np.array([per_chan[k]["coh_on"] for k in ks]), axis=0)
            coh_off = np.nanmedian(
                np.array([per_chan[k]["coh_off"] for k in ks]), axis=0
            )
            rad_p = np.nanmedian(np.array([per_chan[k]["rad"] for k in ks]), axis=0)

            lev = np.nanmedian(lev_ts[:, quiet] if quiet.any() else lev_ts, axis=1)
            rel = np.full(n, np.nan)
            for p in "XY":
                s = pol == p
                med0 = np.nanmedian(lev[s])
                rel[s] = lev[s] / np.nanmedian(lev[s & (lev > 0.1 * med0)])
            sky_p = coh_on - coh_off
            sky0 = np.array(
                [
                    np.nanmedian(sky_p[((ia == i) | (ib == i)) & copol_long])
                    for i in range(n)
                ]
            )
            alive = rel > 0.1
            if has_sky:
                alive &= sky0 > 0.2 * np.nanmedian(sky0)

            def partner_ok(i):
                return (alive[ia] | (ia == i)) & (alive[ib] | (ib == i))

            sky = np.array(
                [
                    np.nanmedian(
                        sky_p[((ia == i) | (ib == i)) & copol_long & partner_ok(i)]
                    )
                    for i in range(n)
                ]
            )
            rad = np.array(
                [
                    np.nanmedian(rad_p[((ia == i) | (ib == i)) & xdish & partner_ok(i)])
                    for i in range(n)
                ]
            )
            y = lev_ts / np.nanmedian(lev_ts, axis=1, keepdims=True)
            stab, burst, skyr = (np.full(n, np.nan) for _ in range(3))
            for p in "XY":
                s = pol == p
                ref = np.nanmedian(y[s & alive], axis=0)
                ly = np.log(np.abs(y[s] / ref))
                d = np.diff(ly, axis=1)
                stab[s] = (
                    MAD_TO_RMS
                    * np.nanmedian(
                        np.abs(d - np.nanmedian(d, axis=1, keepdims=True)), axis=1
                    )
                    / np.sqrt(2)
                )
                hpl = ly - median_filter(np.nan_to_num(ly), size=(1, 31))
                burst[s] = np.nanpercentile(hpl, 99.5, axis=1) - np.nanpercentile(
                    hpl, 0.5, axis=1
                )
                skyr[s] = sky[s] / np.nanmedian(sky[s & alive])
            for k, val in (
                ("level", rel),
                ("stab", stab),
                ("burst", burst),
                ("sky", skyr),
                ("rad", rad),
            ):
                per[k].append(val)

        per = {k: np.array(v) for k, v in per.items()}
        met = {
            "sky_rel": (
                np.nanmedian(per["sky"], axis=0) if has_sky else np.full(n, np.nan)
            ),
            "level": np.nanmedian(per["level"], axis=0),
            "level_min": np.nanmin(per["level"], axis=0),
            "level_max": np.nanmax(per["level"], axis=0),
            "stab": np.nanmedian(per["stab"], axis=0),
            "burst": np.nanmax(per["burst"], axis=0),
            "burst2": self._second_band(per["burst"], np.array(used_band)),
            "rad": np.nanmedian(per["rad"], axis=0),
        }
        live = met["level"] > 0.1
        if has_sky:
            live &= met["sky_rel"] > 0.2
        met["z_stab"] = _robust_z(met["stab"], live)
        met["z_rad"] = _robust_z(met["rad"], live)

        bad = np.zeros(n, dtype=bool)
        why = []
        for i in range(n):
            w = []
            if has_sky and not met["sky_rel"][i] >= self.sky_min:
                w.append(f"sky response {met['sky_rel'][i]:.2f} of the median")
            if not self.level_range[0] <= met["level"][i] <= self.level_range[1]:
                w.append(f"level {met['level'][i]:.2f} of the median")
            if met["level_min"][i] < self.level_min:
                w.append(f"level {met['level_min'][i]:.2f} in a band")
            if met["z_stab"][i] > self.z_stab_max:
                w.append(
                    f"jitter {100 * met['stab'][i]:.2f}% (z={met['z_stab'][i]:.0f})"
                )
            if met["burst2"][i] > self.burst_max:
                w.append(f"bursts {100 * met['burst2'][i]:.0f}% in two bands")
            if met["z_rad"][i] > self.z_rad_max:
                w.append(f"radiometer {met['rad'][i]:.3f} (z={met['z_rad'][i]:.0f})")
            bad[i] = bool(w)
            why.append("; ".join(w))
        return np.column_stack([met[k] for k in METRICS]), bad, why

    @staticmethod
    def _second_band(burst, band):
        """Second-largest over the bands of the largest burst of the blocks of a band."""
        burst = np.nan_to_num(burst, nan=0.0)
        per_band = np.array([burst[band == b].max(axis=0) for b in np.unique(band)])
        if len(per_band) == 1:
            return per_band[0]
        return np.sort(per_band, axis=0)[-2]

    def _update(self, inputmap, metrics, auto_bad, why, ttr):
        out = inputmap.copy()
        out.add_dataset("metrics")
        out.metrics[:] = metrics
        out.add_dataset("auto_bad")
        out.auto_bad[:] = auto_bad

        labels = out.labels
        is_dish = np.asarray(out.input_type[:]) == INPUT_TYPE_DISH
        off_bad = np.asarray(out.offline_bad[:], dtype=bool)
        off_good = np.asarray(out.offline_good[:], dtype=bool)
        rt_bad = np.asarray(out.rt_bad[:], dtype=bool)
        test_bad = auto_bad | (rt_bad if self.rt_mode == "or" else False)
        good = is_dish & ~off_bad & (off_good | ~test_bad)

        old_reason = [r.decode() for r in inputmap.reason[:]]
        reason = []
        for i in range(len(labels)):
            parts = [
                p
                for p in old_reason[i].split("; ")
                if p and (self.rt_mode == "or" or "real-time" not in p)
            ]
            if why[i]:
                parts.append(
                    (
                        "tests (overridden by the feed mask): "
                        if off_good[i]
                        else "tests: "
                    )
                    + why[i]
                )
            if rt_bad[i] and self.rt_mode == "data" and not auto_bad[i] and is_dish[i]:
                parts.append("real-time flagged, kept: passes the tests")
            reason.append("; ".join(parts))
        out.good[:] = good
        out.reason[:] = np.array(reason, dtype="S256")
        out.attrs["badinput_transit_time"] = ttr if ttr is not None else np.nan
        out.attrs["badinput_rt_mode"] = self.rt_mode

        new = labels[is_dish & auto_bad & ~off_bad]
        kept = (
            labels[is_dish & rt_bad & ~auto_bad & ~off_bad]
            if self.rt_mode == "data"
            else []
        )
        self.log.info(
            f"{good.sum()} of {is_dish.sum()} dish inputs used. Failing the tests: "
            f"{list(labels[is_dish & auto_bad])}; not in the feed mask: {list(new)}; "
            f"real-time flagged but passing the tests (kept): {list(kept)}"
        )
        return out


__all__ = ["METRICS", "FlagBadInputs", "InputMap"]
