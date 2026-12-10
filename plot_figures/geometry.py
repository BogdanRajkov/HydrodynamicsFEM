"""
The Geometry interface shared by the device geometries (tunnel.py, star.py, bottle.py), and the loader
for solution files, which works for every geometry.

A geometry knows its shape (mask, extent), how its solution files are loaded (which regions are
NaN-filled separately, and an x offset between the solver's coordinates and the plotting frame), and
how its device panels are drawn (streamlines, axis formatting, scale bar, boundary-condition labels).
The generic drawing code in panels.py uses nothing else about a geometry.

Coordinates: loaded data is in the geometry's plotting frame, which is the solver's frame shifted by
x_offset (the tunnel starts at x = 0 rather than x = -a; the other geometries have no offset).
mask() and fill_regions() are applied while loading, before the shift, so they take the solver's (file)
coordinates. Everything else takes plotting-frame coordinates.
"""
from typing import Any, ClassVar

import numpy as np
from matplotlib import axes, ticker
from postprocessing import Solution, _unpack, fill_nan_with_closest


class Geometry:
    """Base class; subclasses are dataclasses of their dimensions."""
    mask_eps: ClassVar[float] = 0.        # default eps for mask() when loading
    default_nlines: ClassVar[Any] = None  # streamline count(s) used when a panel is not given any, as streamplot takes them

    @property
    def x_offset(self) -> float:
        """Plotting frame = solver frame + (x_offset, 0); none by default."""
        return 0.

    # ---shape---
    def extent(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Bounding box ((x0, y0), (x1, y1)) of the device, in the plotting frame."""
        raise NotImplementedError

    def mask(self, x, y, eps: float | None = None) -> np.ndarray:
        """True for points outside the device; x, y in the solver's (file) coordinates."""
        raise NotImplementedError

    # ---loading---
    def fill_regions(self, x, y) -> list[Any]:
        """
        Parts of the grid whose missing (NaN) values are filled separately, each as an index along the
        first (x) grid axis; x, y in the solver's coordinates. By default the whole grid at once.
        """
        return [slice(None)]

    def load(self, path, indices: Any = slice(None)) -> np.ma.MaskedArray:
        """
        Load a *-sparse-linear.npy file as (x, y, var1, var2, ...) on the regular grid, in the plotting frame:
        NaNs (left by the interpolation, mostly outside the device) are replaced by the nearest value within
        their fill region, every variable is masked outside the device (x and y are not), and x is shifted by
        x_offset. indices selects along the first axis, e.g. slice(4) for (x, y, T, V).
        """
        data = np.moveaxis(np.load(path), -1, 0)
        nvar = data.shape[0] - 2
        regions = self.fill_regions(data[0], data[1])
        for it in range(nvar):
            for region in regions:
                data[2+it, region] = fill_nan_with_closest(data[2+it, region])
        x, y = data[:2]
        mask_2d = self.mask(x, y)
        mask_3d = np.concatenate((
            np.zeros((2,) + x.shape, dtype=bool),
            np.tile(mask_2d, reps=(nvar,) + (1,)*len(mask_2d.shape))
        ))
        if self.x_offset:
            data[0] += self.x_offset
        return np.ma.masked_array(data, mask_3d)[indices]

    # ---colour scales---
    def reference_region(self, x, y) -> np.ndarray:
        """Where the colour scales are centred by default (plotting frame): the whole device."""
        return np.ones(np.shape(x), dtype=bool)

    def reference_mean(self, x, y, z) -> float:
        """Average of the field z over reference_region (masked points ignored)."""
        return np.average(z[self.reference_region(x, y)])

    # ---drawing---
    def streamplot(self, ax: axes.Axes, x, y, ux, uy, *, nlines: Any = None, color: str = "black",
                   line_scale: float = 1.0, smooth: bool | int = True):
        """
        Streamlines (with arrowheads) of the flux (ux, uy) on ax. Generic code (panels.py) may pass only these
        keywords, so every geometry accepts them; a geometry may add keywords of its own (with defaults), and
        may choose different defaults:
            nlines      how many streamlines, in the geometry's own form (None: default_nlines)
            color       line (and arrowhead) colour
            line_scale  factor on the line width and arrowhead size
            smooth      smooth the flux before integrating: True, an int radius in grid points, or False
        """
        raise NotImplementedError

    def format_axes(self, ax: axes.Axes):
        """Tick spacing (and limits, where the geometry has fixed ones) of a device panel."""
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(ticker.MultipleLocator(4))
            axis.set_minor_locator(ticker.MultipleLocator(1))

    def add_scale_bar(self, ax: axes.Axes):
        """Scale bar on a device panel; none by default."""

    def add_outline(self, ax: axes.Axes, **kwargs):
        """Outline of the device; none by default."""

    def add_boundary_conditions(self, ax: axes.Axes, bcs, **kwargs):
        """Boundary-condition labels at the terminals; none by default."""


def load_solution(files, geometry: Geometry, flux_scale: float = 1.0) -> Solution:
    """
    Load a solution from its (main, Q, J) files, e.g. from postprocessing.solution_files(), for any geometry.
    V is converted to mV, and the fluxes are multiplied by flux_scale (e.g. 1000 for mW/um^2 and mA/um^2).
    """
    main, heat, charge = files
    x, y, T, V = _unpack(geometry.load(main, indices=slice(4)))
    qx, qy = _unpack(geometry.load(heat, indices=slice(2, 4)))
    jx, jy = _unpack(geometry.load(charge, indices=slice(2, 4)))
    if flux_scale != 1:
        qx, qy, jx, jy = (f * flux_scale for f in (qx, qy, jx, jy))
    return Solution(x, y, T, V * 1000, qx, qy, jx, jy)
