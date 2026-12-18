"""Ring maps of an array that is not level.

The tasks of :mod:`draco.analysis.ringmapmaker`, with the heights of the feeds. In a
pipeline use ``chord_pipeline.analysis.ringmapmaker.RingMapMaker`` in place of the one
of draco, with the same parameters.
"""

import numpy as np
import scipy.constants
from caput.pipeline import tasklib
from draco.analysis import ringmapmaker
from draco.core import io
from draco.util import tools


class BeamformNS(ringmapmaker.BeamformNS):
    """Form beams on the meridian, with the true positions of the feeds.

    The same as the task of draco, except for the phase of a baseline towards a row of
    the map. The grid of the pathfinder is tilted, and the calibrated visibilities have
    the phase of the true separations. For a source on the meridian at zenith angle
    ``za`` this is ``2 pi / lambda * (north sin(za) + up cos(za))``. draco takes the N-S
    position on the grid for ``north`` and no height, which displaces the sources by
    about the tilt (0.47 deg).

    The positions on the grid (``baselines`` of the telescope) only say where a
    baseline is in the grid. The phases are from ``baselines_enu``. This is exact at
    transit for every row of the map.

    The dirty beam is that of a level array, as in draco.

    Use it with gains that were solved with the true positions, as
    :class:`~chord_pipeline.analysis.calibration.EigenCalibration` does. For
    the parameters see :class:`draco.analysis.ringmapmaker.BeamformNS`.
    """

    def setup(self, tel):
        """Set the telescope.

        Parameters
        ----------
        tel : CHORDPathfinder
            The telescope, with ``baselines`` and ``baselines_enu``.
        """
        self.telescope = io.get_telescope(tel)

    def _north_up(self, gstream):
        """North and up [m] of every baseline of the grid, shape (ew, ns)."""
        tel = self.telescope
        xind, yind, _, _ = ringmapmaker.find_grid_indices(tel.baselines)
        # The index of zero N-S separation depends on the order of the N-S axis
        zero = np.argmin(np.abs(gstream.index_map["ns"][:]))

        shape = (len(gstream.index_map["ew"]), len(gstream.index_map["ns"]))
        north, up = np.zeros(shape), np.zeros(shape)
        north[xind, zero + yind] = tel.baselines_enu[:, 1]
        up[xind, zero + yind] = tel.baselines_enu[:, 2]

        # MakeVisGrid also has the conjugates of the baselines with no E-W separation
        intra = xind == 0
        north[0, zero - yind[intra]] = -tel.baselines_enu[intra, 1]
        up[0, zero - yind[intra]] = -tel.baselines_enu[intra, 2]

        return north, up

    def _ns_weights(self, gstream, lfi, iwv, nsmax):
        """Normalised weights of the baselines of one channel, as in draco."""
        gsw = gstream.weight[:].local_array[:, lfi]

        if self.weight == "inverse_variance":
            gw = gsw.copy()
        elif self.weight == "natural":
            gw = gstream.redundancy[:].astype(np.float32)
        else:
            if self.scaled:
                iwvmin = gstream.freq.min() * 1e6 / scipy.constants.c
            else:
                iwvmin = iwv
            x = 0.5 * (gstream.index_map["ns"][:] * iwv / (nsmax * iwvmin) + 1)
            window = tools.window_generalised(x, window=self.weight)
            gw = np.zeros(gsw.shape, dtype=f"float{self.precision:.0f}")
            gw[:] = window[:, np.newaxis]

        gw *= gsw > 0
        if not self.include_auto:
            gw[..., 0, 0, :] = 0.0

        return gw * tools.invert_no_zero(np.sum(gw, axis=-2))[..., np.newaxis, :]

    def process(self, gstream):
        """Form the beams.

        Parameters
        ----------
        gstream : VisGridStream
            The visibilities on the grid, from `MakeVisGrid`.

        Returns
        -------
        hv : HybridVisStream
        """
        # The weights, the attributes and the dirty beam are those of draco
        hv = super().process(gstream)

        north, up = self._north_up(gstream)
        el = hv.index_map["el"][:]
        # sin and cos of the zenith angle. Path [m] with axes (ew, el, ns)
        cosza = np.sqrt(np.clip(1.0 - el**2, 0.0, None))
        path = north[:, np.newaxis] * el[:, np.newaxis]
        path = path + up[:, np.newaxis] * cosza[:, np.newaxis]

        gsv = gstream.vis[:].local_array
        hvv = hv.vis[:].local_array

        for lfi, fi in gstream.vis[:].enumerate(1):
            iwv = gstream.freq[fi] * 1e6 / scipy.constants.c
            F = np.exp(-2.0j * np.pi * iwv * path).astype(
                f"complex{2 * self.precision:.0f}"
            )
            gw = self._ns_weights(gstream, lfi, iwv, hv.attrs["beamform_ns_nsmax"])
            np.matmul(F, gsv[:, lfi] * gw, out=hvv[:, lfi])

        return hv


class RingMapMaker(
    tasklib.base.group_tasks(
        ringmapmaker.MakeVisGrid, BeamformNS, ringmapmaker.BeamformEW
    )
):
    """Make a ring map, with the true positions of the feeds.

    The same as :class:`draco.analysis.ringmapmaker.RingMapMaker`, with the heights of
    the feeds in :class:`BeamformNS`.
    """

    def setup(self, tel):
        """Set the telescope of the grid and of the beamforming.

        Parameters
        ----------
        tel : CHORDPathfinder
            The telescope.
        """
        super().setup(tel, tel)
