"""
Geometry-independent drawing building blocks for the figures in the geometry modules (tunnel.py,
star.py, bottle.py): colour scales and colorbars, density plots, heat and charge panels, and grids of
device panels.

Anything that depends on the device's shape (streamlines, axis formatting, scale bar, where colour
scales are centred) is delegated to a Geometry (geometry.py). Apart from device_grid, which creates a
figure, every function draws onto an existing Axes and nothing here saves a figure.
"""
from collections.abc import Sequence
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from colorbar import cmap_norm_levels, get_cvals, nested_colorbars
from geometry import Geometry, load_solution
from matplotlib import axes, cm
from postprocessing import Solution

# ---colours and colour scales---
c_red, c_green, c_blue, c_yellow = np.array([
        [206,  30,  65],
        [ 96, 172,  63],
        [ 26,  97, 191],
        [255, 213,  79]
    ])/255
c_cyan = "#29AECB"

temp_colors = ["midnightblue", "#1a61bf", "#006bcf", "#1ea5b4", "orange", "#e65727", "#ce1e41", "maroon"]
div_t, delta_t, prefactor_t = 25, 0.0075, 100/3

volt_cmap = mpl.colormaps["viridis"]
volt_colors = [volt_cmap(x) for x in np.linspace(0, 1, 11)]
_v1, _v2 = 1e-3, 5e-4
volt_cvals = np.array([-1, -0.02, -0.005, -_v1, -_v2, 0, _v2, _v1, 0.005, 0.02, 1])
VOLT_WIDE = (volt_colors, volt_cvals)


def _narrow_volt_scale():
    """7-level voltage scale spanning +-0.06 mV; the +-0.02 colours are interpolated from a 5-level scale."""
    clrs = [volt_cmap(x) for x in np.linspace(0, 1, 5)]
    base = cmap_norm_levels(clrs, [-0.06, -1e-3, 0, 1e-3, 0.06])
    at = lambda v: base["cmap"](base["norm"](v))
    return [clrs[0], at(-0.02)] + clrs[1:-1] + [at(0.02), clrs[-1]], np.array([-0.06, -0.02, -1e-3, 0, 1e-3, 0.02, 0.06])


VOLT_NARROW = _narrow_volt_scale()

vorticity_colors = ["#ff00e6", "#7d0aad", "#010c5e", "grey", "#1d5e01", "#52b528", "#d6c400"]
_vort_lim = 0.01
vorticity_cvals = list(np.array([-1, -1/25, -1/100, 0.0, 1/100, 1/25, 1]) * _vort_lim)
ms_colors = ["#1518d4", "#1eb4fa", "#50b39c", "#d2f200"]


def temp_style(Teq, dT, avT, draft=False, delta=delta_t):
    """contourf kwargs (cmap, norm, locator) for a temperature field centred on avT."""
    return cmap_norm_levels(temp_colors, get_cvals(Teq, max(dT, 0.1), div_t, avT, delta, prefactor_t), draft=draft)


def volt_style(avV, draft=False, scale=VOLT_WIDE, shift=True, nclrs=None):
    """contourf kwargs for a voltage field (in mV); with shift, the inner levels are centred on avV."""
    clrs, cvals = scale
    cvals = np.array(cvals, dtype=float)
    if shift:
        cvals[2:-2] += avV
    return cmap_norm_levels(clrs, cvals, draft=draft, nclrs=nclrs)


def _volt_label(x):
    return f"{x}" if np.abs(x) > 1e-3 else f"{x:.0e}"


def temp_colorbar(ax: axes.Axes, Teq, dT, delta=delta_t):
    cvals = get_cvals(Teq, max(dT, 0.1), div_t, Teq, delta, prefactor_t)
    nested_colorbars(ax, 2, temp_colors, cvals, title="Temperature (K)",
                     label_formatter=lambda x: f"{x}", indices=((0, 8), (1, 7)))


def volt_colorbar(ax: axes.Axes, scale=VOLT_WIDE, indices=((0, 11), (1, 10))):
    clrs, cvals = scale
    nested_colorbars(ax, len(indices), clrs, cvals, title="Voltage (mV)",
                     label_formatter=_volt_label, indices=indices)


# ---device panels---
def density_plot(plot_ax: axes.Axes, geometry: Geometry, data, cbar_ax: axes.Axes | None=None, **kwargs):
    """Filled contour plot of data = (x, y, z), in the geometry's plotting frame."""
    x, y, z = data

    if "levels" not in kwargs:
        kwargs["levels"] = 999

    contours = plot_ax.contourf(x, y, z, zorder=-2, **kwargs)
    plot_ax.set_rasterization_zorder(-1)
    plot_ax.patch.set_facecolor("none")
    plot_ax.set_aspect("equal")

    if cbar_ax is not None:
        if "cmap" in kwargs and "norm" in kwargs:
            plt.colorbar(cm.ScalarMappable(kwargs["norm"], kwargs["cmap"]), cax=cbar_ax)
        else:
            plt.colorbar(contours, cax=cbar_ax)
        cbar_ax.yaxis.set_ticks_position("left")

    geometry.format_axes(plot_ax)
    plot_ax.set_xlabel("x (μm)")
    plot_ax.set_ylabel("y (μm)")

    return contours


def field_panel(ax: axes.Axes, geometry: Geometry, x, y, z, flux, style: dict[str, Any], line_color="black",
                nlines=None, extend="both"):
    """
    Density plot of the scalar z with the streamlines of flux = (ux, uy) on top. nlines is as the geometry's
    streamplot takes it (default: geometry.default_nlines).
    """
    if nlines is None:
        nlines = geometry.default_nlines
    density_plot(ax, geometry, (x, y, z), extend=extend, **style)
    geometry.streamplot(ax, x, y, *flux, smooth=False, line_scale=1.5, color=line_color, nlines=nlines)


def heat_panel(ax: axes.Axes, sol: Solution, geometry: Geometry, Teq, dT, draft=False, nlines=None,
               delta=delta_t, center=None):
    """
    Temperature + heat-flux streamlines. The colour scale is centred on the average T over the geometry's
    reference region (the chamber, for the tunnel) unless center is given.
    """
    avT = geometry.reference_mean(sol.x, sol.y, sol.T) if center is None else center
    style = temp_style(Teq, dT, avT, draft=draft, delta=delta)
    field_panel(ax, geometry, sol.x, sol.y, sol.T, (sol.qx, sol.qy), style, "black", nlines)
    return style


def charge_panel(ax: axes.Axes, sol: Solution, geometry: Geometry, draft=False, nlines=None,
                 scale=VOLT_WIDE, shift=True, nclrs=None, center=None):
    """
    Voltage + charge-current streamlines. The colour scale is centred on the average V over the geometry's
    reference region unless center is given.
    """
    avV = geometry.reference_mean(sol.x, sol.y, sol.V) if center is None else center
    style = volt_style(avV, draft=draft, scale=scale, shift=shift, nclrs=nclrs)
    field_panel(ax, geometry, sol.x, sol.y, sol.V, (sol.jx, sol.jy), style, "white", nlines)
    return style


def format_device_axes(axs: Sequence[Sequence[axes.Axes]] | np.ndarray, geometry: Geometry, frame=False,
                       bar_at: tuple[int, int] | None=(0, 0)):
    """
    Format a 2D grid of device axes (colorbar axes excluded): axis labels on the
    outer axes only, the geometry's tick spacing, and its scale bar (if it has one) on
    axs[bar_at]. With frame=False the axes themselves are hidden.
    """
    nrows = len(axs)
    for r, row in enumerate(axs):
        for c, ax in enumerate(row):
            if r == nrows - 1:
                ax.set_xlabel("x [μm]")
            else:
                ax.xaxis.set_ticklabels([])
                ax.set_xlabel("")
            if c == 0:
                ax.set_ylabel("y [μm]")
            else:
                ax.yaxis.set_ticklabels([])
                ax.set_ylabel("")
            geometry.format_axes(ax)
            if not frame:
                ax.axis("off")
    if bar_at is not None:
        geometry.add_scale_bar(axs[bar_at[0]][bar_at[1]])


def device_grid(solutions, geometry: Geometry, bcs, *, rows=("heat", "charge"), draft=False, lines=None, figsize=None,
                volt_scale=VOLT_WIDE, volt_shift=True, volt_cbar_indices=((0, 11), (1, 10)), frame=False,
                centers=None):
    """
    Grid of device panels: one column per solution and one row per entry of rows
    ("heat": T with heat-flux streamlines, "charge": V with charge-current streamlines),
    with the colorbars in column 0, so axs[row][1:] are the device panels.

    solutions are Solution objects or (main, Q, J) file triples (see postprocessing.solution_files).
    lines gives the streamline counts per column, as the geometry's streamplot takes them
    (for the tunnel: (tunnel, chamber)); by default geometry.default_nlines for every column.
    centers gives, per column, the (T, V) the colour scales are centred on; by default each column's own
    average over the geometry's reference region, so pass the same values to colour several figures identically.
    Nothing is saved: the caller adds titles, boundary conditions etc. to axs, then saves.
    """
    sols = [s if isinstance(s, Solution) else load_solution(s, geometry) for s in solutions]
    nrows, ncols = len(rows), len(sols) + 1
    if figsize is None:
        figsize = (3*ncols - 2, 2.8*nrows)
    if lines is None:
        lines = (geometry.default_nlines,) * len(sols)
    fig, axs = plt.subplots(
        nrows, ncols, figsize=figsize, squeeze=False, layout="constrained",
        gridspec_kw={"hspace": 0.05, "wspace": 0.05}, width_ratios=(1,) + (7,)*len(sols),
    )

    Teq, dT, _ = bcs
    for r, kind in enumerate(rows):
        for col, (sol, nl) in enumerate(zip(sols, lines), start=1):
            if kind == "heat":
                heat_panel(axs[r][col], sol, geometry, Teq, dT, draft=draft, nlines=nl,
                           center=None if centers is None else centers[col-1][0])
            elif kind == "charge":
                charge_panel(axs[r][col], sol, geometry, draft=draft, nlines=nl, scale=volt_scale, shift=volt_shift,
                             center=None if centers is None else centers[col-1][1])
            else:
                raise ValueError(f"unknown row kind {kind!r}")
        if kind == "heat":
            temp_colorbar(axs[r][0], Teq, dT)
        else:
            volt_colorbar(axs[r][0], scale=volt_scale, indices=volt_cbar_indices)

    format_device_axes(axs[:, 1:], geometry, frame=frame)
    return fig, axs
