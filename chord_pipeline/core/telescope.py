"""Simple models for the CHORD array.

Identical to telescope objects in
:py:mod:`drift.telescope.disharray.core.PolarisedDishArray` and
:py:mod:`drift.telescope.disharray.core.PolarisedDishArraySurvey`,
but with the following CHORD defaults:
    * Frequency channels set to the CHORD band (300-1500 MHz with 3276 channels)
    * Observatory location set to the approximate location of the CHORD array
      (currently using CHIME location).
    * Layout set to a grid with 6.3 m EW spacing and 8.5 m NS spacing.
    * Beam pattern set to Airy with a 6 m diameter dish, 50 percent aperture efficiency,
      and -60 dB of cross-polar leakage.
    * System temperature set to 30 K specification and integration time set to 1 day.

Note that these defaults represent a large telescope object to simulate. For smaller
scale runs reduce the number of frequency channels using the `channel_range`
configuration parameter.
"""

import abc
import logging
from typing import Optional

import numpy as np

from caput import config
from caput.pipeline import tasklib
from chord_util import layout as chord_layout

from drift.core.telescope import PolarisedTelescope
from drift.telescope.disharray.core import MultiElevationSurvey, DishArrayMixin
from drift.telescope.disharray.beams import rotate_thetaphi_beam

# CHIME coordinates
CHORD_LATITUDE = 49.3207092194
CHORD_LONGITUDE = -119.6236774310
CHORD_ALTITUDE = 555.372  # m


class _CHORDDefaults(DishArrayMixin, config.Reader, metaclass=abc.ABCMeta):
    """Mixin for a CHORD 528-element array.

    Identical to :py:class:`drift.telescope.disharray.core.DishArrayMixin`
    but with defaults mentioned above.
    """

    # Nominal frequency channels for the intensity mapping backend
    freq_start = config.Property(proptype=float, default=0.0)
    freq_end = config.Property(proptype=float, default=1600.0)
    num_freq = config.Property(proptype=int, default=8192)
    channel_range = config.Property(proptype=list, default=[1536, 7681])

    # Location of the array
    latitude = config.Property(proptype=float, default=CHORD_LATITUDE)
    longitude = config.Property(proptype=float, default=CHORD_LONGITUDE)
    altitude = config.Property(proptype=float, default=CHORD_ALTITUDE)

    # System temperature
    tsys_flat = config.Property(proptype=float, default=30.0)
    ndays = config.Property(proptype=int, default=90)

    # Include auto-correlations
    auto_correlations = config.Property(proptype=bool, default=True)

    # Diameter of the dish in the E-W and N-S direction
    min_u = config.Property(proptype=float, default=6.0)
    min_v = config.Property(proptype=float, default=6.0)

    # Pointing offset in degrees from zenith in the elevation direction
    elevation_pointing_offset = config.Property(proptype=float, default=0.0)

    # Array layout
    layout_spec = config.Property(
        proptype=dict,
        default={
            "type": "grid",
            "grid_ew": 22,
            "grid_ns": 24,
            "spacing_ew": 6.3,
            "spacing_ns": 8.5,
        },
    )

    # Primary beam
    beam_spec = config.Property(
        proptype=dict,
        default={
            "type": "airy",
            "diameter": 6,
            "aperture_efficiency": 0.50,
            "crosspol_type": "scaled",
            "crosspol_scale_dB": -60,
        },
    )

    def beam(
        self, feed_ind: int, freq_ind: int, angpos: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Primary beam pattern. If a beam_obj from a `:py:class:.CustomDishArray`
        that supports a pointing argument is detected, the offset pointing is
        passed through. Otherwise the evaluated HEALPix beam pattern of the
        `single_pointing_telescope` is directly rotated.

        Parameters
        ----------
        feed_ind
            Index of the feed to pass to the `beam_obj`.
        freq_ind
            Frequency index to pass to the `beam_obj`.

        Returns
        -------
            (npix, 2) Beam pattern in sky theta, phi directions. May be complex.
        """
        if angpos is None:
            angpos = self._angpos

        ddec = self.elevation_pointing_offset  # In degrees
        if ddec == 0.0:
            # There is no pointing offset so call the baseclass.
            return super().beam(feed_ind, freq_ind, angpos)
        elif hasattr(self, "beam_obj") and getattr(
            self.beam_obj, "supports_pointing", False
        ):
            # We're working on a CustomDishArray with a beam object that supports a pointing
            # argument.
            altaz_pointing = np.radians(np.array([90 + ddec, 180]))
            return self.beam_obj(
                self, feed_ind, freq_ind, angpos, altaz_pointing=altaz_pointing
            )
        else:
            # We manually rotate the beam which is assumed to be at the zenith
            # pointing in sky Eth, Eph.
            beam = super().beam(feed_ind, freq_ind, angpos)
            return rotate_thetaphi_beam(beam, np.radians(-ddec), angpos)


class CHORD(_CHORDDefaults, PolarisedTelescope):
    """Single pointing CHORD 528-element array."""

    pass


class CHORDSurvey(MultiElevationSurvey, CHORD):
    """Multi-pointing CHORD 528-element array."""

    pass


class _CHORD64Defaults(_CHORDDefaults):
    # Array layout
    layout_spec = config.Property(
        proptype=dict,
        default={
            "type": "grid",
            "grid_ew": 11,
            "grid_ns": 6,
            "spacing_ew": 6.3,
            "spacing_ns": 8.5,
        },
    )


class CHORD64(_CHORD64Defaults, PolarisedTelescope):
    """Single pointing CHORD 64-element array."""

    pass


class CHORD64Survey(MultiElevationSurvey, CHORD64):
    """Multi-pointing CHORD 64-element array."""

    pass


class _InputLayout:
    """Minimal stand-in for a drift layout object: feed positions and polarisations."""

    def __init__(self, feedpositions, polarisation):
        self.feedpositions = feedpositions
        self.polarisation = polarisation


#: Channels of the X-engine data: 300 MHz + 0.1953125 MHz x i, i = 0 ... 6144
XENGINE_FREQ_START = 300.0
XENGINE_CHANNEL_WIDTH = 1600.0 / 8192
XENGINE_NUM_FREQ = 6145


class CHORDPathfinder(_CHORDDefaults, PolarisedTelescope):
    """The CHORD pathfinder: one feed per correlator input.

    The usual way to make it is from the data of a night, with
    :meth:`from_data` or the :class:`TelescopeFromData` task: the channels, the
    inputs (labels, positions, polarisations), the pointing and the inputs not to
    use then all come from the data and its
    :class:`~chord_pipeline.core.container.InputMap`, and match the data by
    construction.

    **Positions of the feeds.** The feeds are on a regular grid, and the plane of the
    grid is tilted (0.41 deg down to the east, 0.22 deg up to the north). The telescope
    has the same positions, in metres, along two sets of axes:

    - ``feedpositions`` (x, y): along the rows and columns of the grid, in its own
      plane. The spacings are exactly regular. Use them to tell which baselines are
      redundant, and where a baseline is in the grid of the ring map.
    - ``feedpositions_enu`` (east, north, up): along the true axes, with the heights.
      Use them for every phase: with the direction of a source along the same axes they
      give the path of its signal. The X-engine's beamformer and
      :class:`~chord_pipeline.analysis.calibration.EigenCalibration` use these.

    ``baselines`` and ``baselines_enu`` are the separations of the unique baselines in
    each of them.

    Both are measured positions: ``feed_positions_m`` of the data or ``x_m``, ``y_m`` of
    the layout file, and the same turned by ``grid_orientation``
    (:func:`chord_util.layout.enu_positions`) or ``ew_m``, ``ns_m``, ``up_m``.

    Calibrated data have the phases of the true positions. A task that takes x, y as
    east and north, as if the array were level, displaces the sources by about the tilt.
    Use :class:`~chord_pipeline.analysis.ringmapmaker.RingMapMaker` for the ring map.
    The beamforming of draco (``BeamFormCat``) uses ``baselines_enu`` if it is a version
    that knows it.

    From a configuration alone (e.g. for simulations) the feeds are those of a
    layout file (:mod:`chord_util.layout`) and the channels those of the X-engine
    (300 MHz + 0.1953125 MHz x i, 6145 channels), so that ``channel_range`` uses the
    same channel indices as the data and
    :class:`~chord_pipeline.core.io.LoadCorrDataFiles`.

    Attributes
    ----------
    layout_file : str, optional
        Layout file, when not made from data. Default the pathfinder layout of
        chord_util.
    bad_inputs : list of str
        Labels of the inputs to remove from the feed mask.
    dec_pointing : float, optional
        Declination [deg] of the pointing. Sets ``elevation_pointing_offset``.
    """

    freq_start = config.Property(proptype=float, default=XENGINE_FREQ_START)
    freq_end = config.Property(
        proptype=float,
        default=XENGINE_FREQ_START + XENGINE_NUM_FREQ * XENGINE_CHANNEL_WIDTH,
    )
    num_freq = config.Property(proptype=int, default=XENGINE_NUM_FREQ)
    channel_range = config.Property(proptype=list, default=None)

    layout_file = config.Property(proptype=str, default=None)
    bad_inputs = config.Property(proptype=list, default=[])
    dec_pointing = config.Property(proptype=float, default=None)

    # Set by from_data
    _data_freq = None
    _data_inputs = None

    def _finalise_config(self):
        super()._finalise_config()
        if self.dec_pointing is not None:
            self.elevation_pointing_offset = self.dec_pointing - self.latitude
        if self._data_inputs is not None:
            labels, chan_id, pos, enu, pol = self._data_inputs
        else:
            layout = chord_layout.read_layout(self.layout_file)
            labels = np.asarray(layout["label"]).astype(str)
            chan_id = np.asarray(layout["chan_id"]).astype(int)
            enu = np.column_stack([layout["ew_m"], layout["ns_m"], layout["up_m"]])
            pos = np.column_stack([layout["x_m"], layout["y_m"]])
            if not np.all(np.isfinite(pos)):
                raise ValueError(
                    "The layout file has heights but not the positions on the grid "
                    "(x_m, y_m): write it with chord_util.layout.write_layout."
                )
            pol = np.asarray(layout["pol"]).astype(str)
        self.feedpositions_enu = np.array(enu, dtype=np.float64)
        self.layout_obj = _InputLayout(
            np.asarray(pos, dtype=np.float64), np.asarray(pol).astype(str)
        )
        self.input_labels = np.asarray(labels).astype(str)
        self.input_chan_id = np.asarray(chan_id).astype(int)

    @property
    def baselines_enu(self):
        """The unique baselines east, north and up [m], shape (nbase, 3).

        In the order and with the sign of ``baselines``.
        """
        feed_a, feed_b = self.uniquepairs.T
        return self.feedpositions_enu[feed_a] - self.feedpositions_enu[feed_b]

    @classmethod
    def from_data(cls, data, inputmap=None, **conf):
        """Make the telescope of a timestream.

        Parameters
        ----------
        data : CHORDTimeStream
            The data (X-engine files or a saved timestream): channels
            (``index_map/freq``), inputs (``index_map/input``, ``input_info``) and
            pointing (attributes).
        inputmap : InputMap, optional
            The inputs to use (:class:`~chord_pipeline.core.dataquery.QueryInputs`).
            Default all.
        **conf
            Other configuration of the telescope (e.g. ``beam_spec``,
            ``tsys_flat``). ``bad_inputs`` and ``dec_pointing``, if given, override
            the input map and the data.
        """
        from chord_ephem.observers import chord

        freq = data.index_map["freq"]
        freq = np.asarray(
            freq["centre"] if freq.dtype.names else freq, dtype=np.float64
        )
        labels = _labels(data.index_map["input"])
        chan_id = np.asarray(data.index_map["input"]["chan_id"]).astype(int)
        info = data["input_info"]
        # The X-engine gives the positions on its grid, and the orientation of the grid
        pos = info["feed_positions_m"][:]
        enu = chord_layout.enu_positions(pos, data.attrs.get("grid_orientation"))
        pol = np.where(np.asarray(info["pol"][:]) == 0, "X", "Y")

        if inputmap is not None:
            if not np.array_equal(inputmap.labels, labels):
                raise ValueError(
                    "The input map is not that of these data (inputs differ)."
                )
            conf.setdefault("bad_inputs", list(inputmap.bad_labels))
        if "dec_pointing" not in conf:
            conf["dec_pointing"] = chord_layout.pointing_dec(data.attrs)

        lat, lon = data.attrs.get("itrs_lat_deg"), data.attrs.get("itrs_lon_deg")
        if lat is not None and (
            abs(lat - chord.latitude) > 1e-3 or abs(lon - chord.longitude) > 1e-3
        ):
            logging.getLogger(__name__).warning(
                f"Site of the data ({lat:.5f}, {lon:.5f}) differs from chord_ephem's "
                f"({chord.latitude:.5f}, {chord.longitude:.5f}); using chord_ephem's."
            )
        conf.setdefault("latitude", chord.latitude)
        conf.setdefault("longitude", chord.longitude)

        tel = cls.__new__(cls)
        tel._data_freq = freq
        tel._data_inputs = (labels, chan_id, pos[:, :2], enu, pol)
        tel.__init__()
        tel.read_config(conf)
        return tel

    def calculate_frequencies(self):
        """The channels of the data when made from data, else the X-engine channels."""
        if self._data_freq is not None:
            self._frequencies = np.array(self._data_freq, dtype=np.float64)
            return
        super().calculate_frequencies()

    @property
    def input_index(self):
        """Index map of the inputs, to match them with those of the data."""
        out = np.zeros(
            len(self.input_labels),
            dtype=[("chan_id", "u2"), ("correlator_input", "U32")],
        )
        out["chan_id"] = self.input_chan_id
        out["correlator_input"] = self.input_labels
        return out

    def _unique_beams(self):
        beam_map, beam_mask = super()._unique_beams()
        good = ~np.isin(self.input_labels, self.bad_inputs)
        return beam_map, beam_mask & good[:, None] & good[None, :]


def _labels(index_map_input):
    return np.array(
        [
            x.decode() if isinstance(x, bytes) else str(x)
            for x in index_map_input["correlator_input"]
        ]
    )


class TelescopeFromData(tasklib.base.MPILoggedTask):
    """Make the pathfinder telescope from the data of a night.

    Takes the first timestream and its input map (``in: [tstream, inputmap]``) and
    outputs a
    :class:`CHORDPathfinder` with the channels, inputs and pointing of the data and
    the inputs to use of the input map (:meth:`CHORDPathfinder.from_data`). Later
    timestreams are ignored. Tasks that need the telescope get it with
    ``requires: tel``.

    Attributes
    ----------
    telescope_config : dict
        Other configuration of the telescope (``beam_spec``, ``tsys_flat``, ...).
    """

    telescope_config = config.Property(proptype=dict, default={})

    _done = False

    def next(self, data, inputmap):
        """Make the telescope (once).

        Parameters
        ----------
        data : CHORDTimeStream
            Timestream of the night.
        inputmap : InputMap
            The inputs to use (:class:`~chord_pipeline.core.dataquery.QueryInputs`).

        Returns
        -------
        tel : CHORDPathfinder
            The telescope (only for the first timestream).
        """
        if self._done:
            return None
        self._done = True
        tel = CHORDPathfinder.from_data(data, inputmap, **dict(self.telescope_config))
        self.log.info(
            f"Telescope from the data: {len(tel.frequencies)} channels "
            f"({tel.frequencies[0]:.3f}-{tel.frequencies[-1]:.3f} MHz), {tel.nfeed} inputs "
            f"({len(tel.bad_inputs)} not used), pointing Dec {tel.elevation_pointing_offset + tel.latitude:.3f} deg"
        )
        return tel
