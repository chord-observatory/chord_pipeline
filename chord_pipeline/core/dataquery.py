"""Tasks for finding the data of a night and describing its inputs.

The CHORD analogue of ``ch_pipeline.core.dataquery``. CHIME queries a database for
the files and for the correlator inputs; the pathfinder has no database, so:

- :class:`QueryAcquisitions` finds the X-engine files of a night (a transit of the
  calibrator, in whichever acquisition holds it) or of one or more acquisitions,
  optionally only those around a source transit or within a time range. The data directory is not fixed: it is the ``data_root`` parameter, or the
  ``CHORD_DATA_ROOT`` environment variable, or the known location on the cluster
  or at the compute site.
- :class:`QueryInputs` describes the inputs of a timestream, from the timestream
  itself: labels, positions and polarisations recorded by the X-engine, the
  fraction of the time each input was flagged by the real-time pipeline, and the
  offline additions of the feed mask history
  (:mod:`chord_util.layout`, ``pathfinder_feedmask.yaml``). It returns an
  :class:`~chord_pipeline.core.container.InputMap` saying which inputs to use, and
  why the others are not used. Save it next to the gains, so that the inputs used
  for a night stay known when the feed mask history changes.

A typical start of a calibration configuration:

.. code-block:: yaml

    - type: chord_pipeline.core.dataquery.QueryAcquisitions
      out: files
      params:
        night: '2026-11-06'          # UTC date of the transit; all acquisitions searched
        source: TAU_A
        source_window: 3.55          # hours on each side of the transit

    - type: chord_pipeline.core.io.LoadCorrDataFiles
      requires: files
      out: tstream

    - type: chord_pipeline.core.dataquery.QueryInputs
      in: tstream
      out: inputmap
      params:
        save: true
        output_name: "inputmap_{tag}.h5"

    - type: chord_pipeline.core.telescope.TelescopeFromData
      in: [tstream, inputmap]
      out: tel

    - type: chord_pipeline.analysis.inputs.SelectGoodInputs
      in: [tstream, inputmap]
      out: tstream_good
"""

from __future__ import annotations

import datetime
import glob
import os
import re

import h5py
import numpy as np
from caput import config, mpiarray
from caput.pipeline import tasklib
from chord_util import layout as chord_layout

from .container import INPUT_TYPE_DISH, InputMap

#: Environment variable with the directory holding the acquisitions
DATA_ROOT_ENV = "CHORD_DATA_ROOT"

#: Known locations of the X-engine data, tried in order when neither ``data_root``
#: nor ``CHORD_DATA_ROOT`` is set; the first that exists is used. Each exists on one
#: machine only, so the right one is found on the cluster and at the compute site.
DEFAULT_DATA_ROOTS = (
    # Fir cluster
    "/project/rrg-kmsmith/chord-data/kotekan_vis_files/subset",
    # compute site
    "/mnt/cs00/data/kotekan_vis_files/subset",
)

_FNAME_RE = re.compile(r"vis_(\d+)_\d{8}T_\d{6}_\d{9}\.h5$")


def abs_file_idx(path):
    """The absolute file index encoded in an X-engine file name (-1 if none)."""
    m = _FNAME_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else -1


def resolve_data_root(data_root=None):
    """The directory holding the acquisitions.

    ``data_root`` if given, else ``$CHORD_DATA_ROOT``, else the first existing
    directory of :data:`DEFAULT_DATA_ROOTS`.
    """
    if data_root:
        return data_root
    env = os.environ.get(DATA_ROOT_ENV)
    if env:
        return env
    for root in DEFAULT_DATA_ROOTS:
        if os.path.isdir(root):
            return root
    raise RuntimeError(
        f"No data directory: give `data_root`, or set {DATA_ROOT_ENV} "
        "(the directory holding the acq_* directories)."
    )


def to_unix(t):
    """UNIX time from a number, an ISO string (UTC if no zone) or a datetime."""
    if t is None:
        return None
    if isinstance(t, int | float | np.integer | np.floating):
        return float(t)
    if isinstance(t, str):
        t = datetime.datetime.fromisoformat(t.replace("Z", "+00:00"))
    if isinstance(t, datetime.datetime):
        if t.tzinfo is None:
            t = t.replace(tzinfo=datetime.timezone.utc)
        return t.timestamp()
    raise TypeError(f"Can't interpret {t!r} as a time.")


def file_time_range(path):
    """First and last time [UNIX] of the filled time bins of an X-engine file."""
    with h5py.File(path, "r") as fh:
        t_ns = fh["time_center_t_inst_ns"][:]
    t_ns = t_ns[t_ns != 0]
    if len(t_ns) == 0:
        return np.nan, np.nan
    return float(t_ns.min()) * 1e-9, float(t_ns.max()) * 1e-9


def source_transit(source, after):
    """First transit of a catalogue source after a UNIX time, at the CHORD site."""
    import fluxcat
    from chord_ephem.observers import chord

    body = fluxcat.FluxCatalog[source].skyfield
    return float(chord.transit_times(body, after)[0])


def source_transits(source, t0, t1):
    """All transits [UNIX] of a catalogue source between two UNIX times."""
    import fluxcat
    from chord_ephem.observers import chord

    body = fluxcat.FluxCatalog[source].skyfield
    return [float(t) for t in np.atleast_1d(chord.transit_times(body, t0, t1))]


def to_date(night):
    """The UTC date of a night: ``YYYY-MM-DD`` string, date, datetime or UNIX time."""
    if isinstance(night, datetime.datetime):
        return (
            (night if night.tzinfo else night.replace(tzinfo=datetime.timezone.utc))
            .astimezone(datetime.timezone.utc)
            .date()
        )
    if isinstance(night, datetime.date):
        return night
    if isinstance(night, str) and len(night) == 10:
        return datetime.date.fromisoformat(night)
    return datetime.datetime.fromtimestamp(to_unix(night), datetime.timezone.utc).date()


def acquisition_span(files):
    """First and last time [UNIX] of an acquisition, from its sorted files.

    Files with no filled time bins (possible at the ends), or that can't be read as
    X-engine files, are skipped; NaN if there is none.
    """

    def span(f):
        try:
            return file_time_range(f)
        except (OSError, KeyError):
            return np.nan, np.nan

    t0 = next((t for t, _ in map(span, files) if np.isfinite(t)), np.nan)
    t1 = next((t for _, t in map(span, reversed(files)) if np.isfinite(t)), np.nan)
    return t0, t1


def _acquisition_files(acquisition, data_root=None):
    """The files of each acquisition matching the names or patterns, by directory."""
    root = None
    out = {}
    for acq in acquisition:
        if not os.path.isabs(acq):
            root = root or resolve_data_root(data_root)
            acq = os.path.join(root, acq)
        for d in sorted(glob.glob(acq)):
            files = sorted(glob.glob(f"{d}/vis_*.h5"), key=abs_file_idx)
            if files:
                out[os.path.basename(os.path.normpath(d))] = files
    return out


def find_transit(source, acquisition="acq_*", night=None, window=3.55, data_root=None):
    """The acquisition holding a transit of a source and the files around it.

    Gains are valid within one acquisition only (each restart of the F-engine or
    kotekan changes the delays), so the files are taken from the acquisition that
    holds the transit only. Where a restart falls within the window, the window is
    cut there.

    Parameters
    ----------
    source : str
        A source of the flux catalogue, e.g. ``TAU_A``.
    acquisition : str or list
        Acquisition names, patterns or paths to search. Default all (``acq_*``).
    night : str, date or float, optional
        The UTC date of the transit (``YYYY-MM-DD``). Default: the first transit
        in the data of `acquisition`.
    window : float
        Hours on each side of the transit.
    data_root : str, optional
        See :func:`resolve_data_root`.

    Returns
    -------
    found : dict
        ``acquisition`` (name), ``transit`` (UNIX), ``files`` (within the window, in
        that acquisition), ``before`` and ``after`` (hours of the window covered on
        each side of the transit), and ``transits`` (all the transits of the source
        in that acquisition).
    """
    acquisition = [acquisition] if isinstance(acquisition, str) else list(acquisition)
    by_acq = _acquisition_files(acquisition, data_root)
    if not by_acq:
        raise RuntimeError(f"No acquisition found for {acquisition}.")

    if night is not None:
        # Only the acquisitions whose names (start times) are not after the night
        # can hold its transit; the first transit after 00:00 UTC is that night's
        date = to_date(night)
        day0 = datetime.datetime.combine(date, datetime.time(), datetime.timezone.utc)
        transit = source_transit(source, day0.timestamp())
        names = [
            a
            for a in by_acq
            if not re.match(r"acq_\d{8}_", a) or a[4:12] <= f"{date:%Y%m%d}"
        ]
    else:
        names = list(by_acq)

    # The acquisition holding the transit. For a night, searched backwards from the
    # latest acquisition started by then, until one ends before the transit
    # (acquisitions do not overlap); otherwise the first transit in the data.
    holder = None
    if night is not None:
        for a in sorted(names, reverse=True):
            a0, a1 = acquisition_span(by_acq[a])
            if a0 <= transit <= a1:
                holder = a
                break
            if a1 < transit:
                break
        if holder is None:
            stamp = datetime.datetime.fromtimestamp(transit, datetime.timezone.utc)
            raise RuntimeError(
                f"No acquisition holds the {source} transit of "
                f"{stamp:%Y-%m-%d %H:%M} UTC."
            )
    else:
        spans = sorted(
            (acquisition_span(fs) + (a,) for a, fs in by_acq.items()),
            key=lambda x: (np.isnan(x[0]), x[0]),
        )
        for a0, a1, a in spans:
            if np.isfinite(a0):
                transit = source_transit(source, a0)
                if transit <= a1:
                    holder = a
                    break
        if holder is None:
            raise RuntimeError(f"No {source} transit in {', '.join(by_acq)}.")

    half = window * 3600.0
    files = []
    for f in by_acq[holder]:
        t0, t1 = file_time_range(f)
        if np.isfinite(t0) and t1 >= transit - half and t0 <= transit + half:
            files.append(f)

    transits = source_transits(source, a0, a1)

    return {
        "acquisition": holder,
        "transit": transit,
        "files": files,
        "before": min(transit - a0, half) / 3600.0,
        "after": min(a1 - transit, half) / 3600.0,
        "transits": transits,
    }


class QueryAcquisitions(tasklib.base.MPILoggedTask):
    """Find the X-engine files of a night or of one or more acquisitions.

    The CHORD analogue of ch_pipeline's ``QueryDatabase``: returns (from `setup`)
    the list of files to pass to :class:`~chord_pipeline.core.io.LoadCorrDataFiles`,
    sorted by their absolute file index.

    CHIME processes a sidereal day at a time, whatever the acquisitions. Here the
    unit is a night, i.e. a transit of the calibrator: with `source` the files are
    those within `source_window` of a transit, taken from the one acquisition that
    holds the transit (gains do not carry over a restart), so an acquisition that
    spans several nights gives one night per configuration (choose it with `night`)
    and a restart within the window cuts the window.

    Attributes
    ----------
    acquisition : str or list, optional
        Name(s) of the acquisition directories (e.g.
        ``acq_20261106_022138_583192542``), or full paths. Glob patterns are allowed.
        Default: all (``acq_*``), which needs `night`.
    data_root : str, optional
        Directory holding the acquisitions, for names that are not full paths.
        Default ``$CHORD_DATA_ROOT``, else the location on the cluster or at the
        compute site (:data:`DEFAULT_DATA_ROOTS`).
    night : str, optional
        UTC date (``YYYY-MM-DD``) of the transit of `source` to process. Default:
        the first transit in the data.
    start_time, end_time : float or str, optional
        Keep only the files with data in this range (UNIX time or ISO string, UTC).
    source : str, optional
        Keep only the files within `source_window` of a transit of this source (a
        name of the flux catalogue, e.g. ``TAU_A``), in the acquisition holding it.
    source_window : float
        Hours on each side of the transit. Default 3.55 (2560 samples of 10 s).
    min_window : float
        Stop if the acquisition covers less than this many hours on either side of
        the transit. Default 1.0.
    file_range : list, optional
        ``[start, stop]`` of the (sorted) files, applied after the other
        selections.
    """

    acquisition = config.Property(
        proptype=lambda x: [x] if isinstance(x, str) else list(x), default=None
    )
    data_root = config.Property(proptype=str, default=None)
    night = config.Property(default=None)
    start_time = config.Property(default=None)
    end_time = config.Property(default=None)
    source = config.Property(proptype=str, default=None)
    source_window = config.Property(proptype=float, default=3.55)
    min_window = config.Property(proptype=float, default=1.0)
    file_range = config.Property(proptype=list, default=None)

    def setup(self):
        """Find the files.

        Returns
        -------
        files : list
            The files, sorted by their absolute file index.
        """
        # As ch_pipeline's QueryDatabase: search on rank 0 only and broadcast; an
        # error on rank 0 is broadcast too, so that no rank is left waiting
        files, msg, err = None, None, None
        if self.comm.rank == 0:
            try:
                files, msg = self._find()
            except Exception as e:  # noqa: BLE001 (re-raised on every rank)
                err = e
        files, msg, err = self.comm.bcast((files, msg, err), root=0)
        self.comm.Barrier()
        if err is not None:
            raise err

        if not files:
            raise RuntimeError(f"No files found for {self.acquisition}: {msg}")

        self.log.info(f"Found {len(files)} files. {msg}")
        return files

    def _find(self):
        for name in ("night", "start_time", "end_time"):
            if isinstance(getattr(self, name), datetime.date):
                raise ValueError(
                    f"Quote `{name}` in the config (e.g. {name}: '2026-11-06'): an "
                    "unquoted YAML date can't be saved in the history of the outputs."
                )
        if self.night is not None and self.source is None:
            raise ValueError("`night` needs `source` (the calibrator).")
        acquisition = self.acquisition
        if acquisition is None:
            if self.night is None:
                raise ValueError("Give `acquisition`, or `night` and `source`.")
            acquisition = ["acq_*"]

        if self.source is not None:
            found = find_transit(
                self.source,
                acquisition,
                night=self.night,
                window=self.source_window,
                data_root=self.data_root,
            )
            files = found["files"]

            def utc(t):
                return datetime.datetime.fromtimestamp(t, datetime.timezone.utc)

            msg = (
                f"{found['acquisition']}: {self.source} transit "
                f"{utc(found['transit']):%Y-%m-%d %H:%M:%S} UTC, "
                f"-{found['before']:.2f} h / +{found['after']:.2f} h "
                f"(window +-{self.source_window} h). "
            )
            if min(found["before"], found["after"]) < self.source_window - 1e-3:
                msg += "The window is cut by the start or end of the acquisition. "
            others = [t for t in found["transits"] if abs(t - found["transit"]) > 3600]
            if others:
                msg += (
                    "The acquisition holds other transits, on "
                    + ", ".join(f"{utc(t):%Y-%m-%d}" for t in others)
                    + " (select them with `night`). "
                )
            need = min(self.min_window, self.source_window)
            if min(found["before"], found["after"]) < need - 1e-6:
                raise RuntimeError(
                    f"Less than {need} h of data on one side of the transit. " + msg
                )
        else:
            by_acq = _acquisition_files(acquisition, self.data_root)
            files = sorted((f for fs in by_acq.values() for f in fs), key=abs_file_idx)
            msg = ""

        t0, t1 = to_unix(self.start_time), to_unix(self.end_time)
        if files and (t0 is not None or t1 is not None):
            span = np.array([file_time_range(f) for f in files])
            keep = np.isfinite(span[:, 0])
            if t0 is not None:
                keep &= span[:, 1] >= t0
            if t1 is not None:
                keep &= span[:, 0] <= t1
            files = [f for f, k in zip(files, keep) if k]

        if self.file_range is not None:
            files = files[slice(*self.file_range)]
        return files, msg


def _feedmask_entry(time, path=None):
    """The feed mask history entry holding at a UNIX time, or None."""
    entries = [
        e for e in chord_layout.read_feedmask(path) if to_unix(e["start"]) <= time
    ]
    return entries[-1] if entries else None


def _labels(index_map_input):
    return np.array(
        [
            x.decode() if isinstance(x, bytes) else str(x)
            for x in index_map_input["correlator_input"]
        ]
    )


class QueryInputs(tasklib.base.ContainerTask):
    """Describe the inputs of a timestream and choose the ones to use.

    The CHORD analogue of ch_pipeline's ``QueryInputs``, but from the data: the
    X-engine records the labels, positions and polarisations of the inputs
    (``input_info``) and the real-time input flags (``input_flags``). An input is
    used when it is a dish input and

    - it is flagged by the real-time pipeline for at most `rt_threshold` of the
      time, unless the feed mask history lists it as good (``good_inputs`` of an
      entry: a real-time false positive), and
    - the feed mask history does not list it as bad (``bad_inputs``: found by
      inspection).

    The entry of the history is the last one starting before the middle of the
    data. The layout of the data is compared with the reference layout of
    chord_util (new inputs, moved inputs).

    Attributes
    ----------
    feedmask_file : str, optional
        Feed mask history. Default the one of chord_util. On the compute site, point
        this at a copy that the people inspecting the data can edit.
    use_feedmask : bool
        Apply the feed mask history. Default True.
    rt_threshold : float
        Largest fraction of the time an input may be flagged by the real-time
        pipeline. Default 0.5.
    layout_file : str, optional
        Reference layout. Default the one of chord_util.
    layout_tol : float
        Largest difference [m] between the positions in the data and in the
        reference layout. Default 0.01.
    layout_check : str
        "warn" (default), "error" or "off": what to do when the layout of the data
        differs from the reference.
    cache : bool
        Describe only the first timestream, and return the same input map for the
        next ones. Default False.
    """

    feedmask_file = config.Property(proptype=str, default=None)
    use_feedmask = config.Property(proptype=bool, default=True)
    rt_threshold = config.Property(proptype=float, default=0.5)
    layout_file = config.Property(proptype=str, default=None)
    layout_tol = config.Property(proptype=float, default=0.01)
    layout_check = config.enum(["warn", "error", "off"], default="warn")
    cache = config.Property(proptype=bool, default=False)

    _cached = None

    def process(self, ts):
        """Make the input map of a timestream.

        Parameters
        ----------
        ts : CHORDTimeStream
            Unstacked timestream (from the X-engine files or a saved timestream).

        Returns
        -------
        inputmap : InputMap
            One entry per input of `ts`, in the same order.
        """
        if self.cache and self._cached is not None:
            return self._cached

        labels = _labels(ts.input)
        ninput = len(labels)
        info = ts["input_info"]
        pos = np.asarray(info["feed_positions_m"][:], dtype=np.float64)
        pol = np.where(np.asarray(info["pol"][:]) == 0, "X", "Y")
        itype = np.asarray(info["type"][:])

        # Real-time input flags: fraction of the time flagged
        rt_frac = np.zeros(ninput)
        if "input_flags" in ts.datasets:
            flags = ts.input_flags[:]
            if isinstance(flags, mpiarray.MPIArray):
                flags = flags.allgather()
            flags = np.asarray(flags, dtype=np.float64)
            if flags.shape[1] > 0:
                rt_frac = 1.0 - np.mean(flags > 0, axis=1)
        else:
            self.log.warning(
                "No input_flags in the timestream: real-time flags not used."
            )

        # Feed mask history at the middle of the data
        time = np.asarray(ts.time)
        tmid = 0.5 * (float(time[0]) + float(time[-1]))
        entry = _feedmask_entry(tmid, self.feedmask_file) if self.use_feedmask else None
        offline_bad = dict(entry.get("bad_inputs") or {}) if entry else {}
        offline_good = dict(entry.get("good_inputs") or {}) if entry else {}
        if self.use_feedmask and entry is None:
            self.log.warning(
                "No feed mask entry before the data: only the real-time flags are used."
            )

        unknown = sorted(set(offline_bad) - set(labels))
        if unknown:
            self.log.warning(f"Feed mask inputs not in the data: {unknown}")

        is_dish = itype == INPUT_TYPE_DISH
        rt_bad = rt_frac > self.rt_threshold
        is_off_bad = np.isin(labels, list(offline_bad))
        is_off_good = np.isin(labels, list(offline_good))
        good = is_dish & ~is_off_bad & ~(rt_bad & ~is_off_good)

        reason = []
        for i, lab in enumerate(labels):
            why = []
            if not is_dish[i]:
                why.append("not a dish input")
            if rt_bad[i] and not is_off_good[i]:
                why.append(f"real-time flagged {100 * rt_frac[i]:.0f}% of the time")
            if is_off_bad[i]:
                why.append(f"feed mask: {offline_bad[lab]}")
            if rt_bad[i] and is_off_good[i]:
                why.append(
                    f"real-time flagged but kept (feed mask: {offline_good[lab]})"
                )
            reason.append("; ".join(why))

        self._check_layout(
            labels,
            chord_layout.enu_positions(pos, ts.attrs.get("grid_orientation")),
            pol,
        )

        out = InputMap(input=ts.input, attrs_from=ts, distributed=False, comm=ts.comm)
        out.feed_positions[:] = pos
        out.pol[:] = pol.astype("S1")
        out.input_type[:] = itype
        out.rt_flag_frac[:] = rt_frac
        out.rt_bad[:] = rt_bad
        out.offline_bad[:] = is_off_bad
        out.offline_good[:] = is_off_good
        out.good[:] = good
        out.reason[:] = np.array(reason, dtype="S256")
        out.attrs["rt_threshold"] = self.rt_threshold
        out.attrs["feedmask_entry_start"] = str(entry["start"]) if entry else ""
        out.attrs["feedmask_entry_acquisition"] = str(
            (entry or {}).get("acquisition") or ""
        )
        out.attrs["feedmask_file"] = str(
            self.feedmask_file or chord_layout.FEEDMASK_FILE
        )

        bad = labels[~good & is_dish]
        self.log.info(
            f"{good.sum()} of {is_dish.sum()} dish inputs used; {is_dish.sum() - good.sum()} not used: "
            f"{rt_bad.sum()} real-time flagged (> {100 * self.rt_threshold:.0f}% of the time), "
            f"{is_off_bad.sum()} from the feed mask entry {out.attrs['feedmask_entry_start']}; "
            f"{list(bad)}"
        )
        only_rt = labels[rt_bad & ~is_off_bad & ~is_off_good & is_dish]
        if len(only_rt):
            self.log.info(f"Flagged by the real-time pipeline only: {list(only_rt)}")

        if self.cache:
            self._cached = out
        return out

    def _check_layout(self, labels, pos, pol):
        if self.layout_check == "off":
            return
        ref = chord_layout.read_layout(self.layout_file)
        ref_lab = np.asarray(ref["label"]).astype(str)
        problems = []
        new = sorted(str(x) for x in set(labels) - set(ref_lab))
        if new:
            problems.append(f"inputs not in the reference layout: {new}")
        common = [lab for lab in labels if lab in set(ref_lab)]
        ri = {lab: i for i, lab in enumerate(ref_lab)}
        di = {lab: i for i, lab in enumerate(labels)}
        for lab in common:
            j, k = ri[lab], di[lab]
            off = np.linalg.norm(
                [ref[c][j] - pos[k, i] for i, c in enumerate(("ew_m", "ns_m", "up_m"))]
            )
            if not off <= self.layout_tol:
                problems.append(f"{lab} moved by {off:.3f} m from the reference layout")
            if str(ref["pol"][j]) != pol[k]:
                problems.append(
                    f"{lab}: pol {pol[k]} in the data, {ref['pol'][j]} in the reference layout"
                )
        if not problems:
            return
        msg = "Layout of the data differs from the reference: " + "; ".join(
            problems[:20]
        )
        if self.layout_check == "error":
            raise ValueError(msg)
        self.log.warning(msg)
