"""
Drawing building blocks for the figures in plotting.py.

Every function here draws onto an existing Axes; none of them creates or saves
a figure. Data loading and analysis live in postprocessing.py.
"""
from collections.abc import Sequence
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import axes, cm, ticker
from matplotlib.patches import Arc, Circle, PathPatch, Rectangle
from matplotlib.path import Path
from scipy.interpolate import CubicSpline

import streamlines
from colorbar import cmap_norm_levels, get_cvals, nested_colorbars
from postprocessing import Solution, chamber_mean, temperature_inversion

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
def density_plot(plot_ax: axes.Axes, dims, data, cbar_ax: axes.Axes | None=None, **kwargs):
    x, y, z = data

    if "levels" not in kwargs:
        kwargs["levels"] = 999

    xp = x + dims[0]
    contours = plot_ax.contourf(xp, y, z, zorder=-2, **kwargs)
    plot_ax.set_rasterization_zorder(-1)
    plot_ax.patch.set_facecolor("none")
    plot_ax.set_aspect("equal")

    if cbar_ax is not None:
        if "cmap" in kwargs and "norm" in kwargs:
            plt.colorbar(cm.ScalarMappable(kwargs["norm"], kwargs["cmap"]), cax=cbar_ax)
        else:
            plt.colorbar(contours, cax=cbar_ax)
        cbar_ax.yaxis.set_ticks_position("left")

    for axis in (plot_ax.xaxis, plot_ax.yaxis):
        axis.set_major_locator(ticker.MultipleLocator(4))
        axis.set_minor_locator(ticker.MultipleLocator(1))
    plot_ax.set_xlabel("x (μm)")
    plot_ax.set_ylabel("y (μm)")

    return contours


def field_panel(ax: axes.Axes, dims, x, y, z, flux, style: dict[str, Any], line_color="black",
                nlines=(2, 3), extend="both"):
    """Density plot of the scalar z with the streamlines of flux = (ux, uy) on top."""
    density_plot(ax, dims, (x, y, z), extend=extend, **style)
    streamlines.solenoidal_streamplot(ax, (x, y, *flux), dims, smooth=False, line_scale=1.5,
                                      color=line_color, nlines=nlines)


def heat_panel(ax: axes.Axes, sol: Solution, dims, Teq, dT, draft=False, nlines=(2, 3),
               delta=delta_t, center=None):
    """Temperature + heat-flux streamlines. The colour scale is centred on the chamber-average T unless center is given."""
    avT = chamber_mean(sol.x, sol.T, dims[0]) if center is None else center
    style = temp_style(Teq, dT, avT, draft=draft, delta=delta)
    field_panel(ax, dims, sol.x, sol.y, sol.T, (sol.qx, sol.qy), style, "black", nlines)
    return style


def charge_panel(ax: axes.Axes, sol: Solution, dims, draft=False, nlines=(2, 3),
                 scale=VOLT_WIDE, shift=True, nclrs=None, center=None):
    """Voltage + charge-current streamlines. The colour scale is centred on the chamber-average V unless center is given."""
    avV = chamber_mean(sol.x, sol.V, dims[0]) if center is None else center
    style = volt_style(avV, draft=draft, scale=scale, shift=shift, nclrs=nclrs)
    field_panel(ax, dims, sol.x, sol.y, sol.V, (sol.jx, sol.jy), style, "white", nlines)
    return style


def format_device_axes(axs: Sequence[Sequence[axes.Axes]] | np.ndarray, dims, frame=False, bar_at: tuple[int, int] | None=(0, 0)):
    """
    Format a 2D grid of device axes (colorbar axes excluded): axis labels on the
    outer axes only, shared tick spacing, and a scale bar on axs[bar_at]. With
    frame=False the axes themselves are hidden.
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
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(ticker.MultipleLocator(4))
                axis.set_minor_locator(ticker.MultipleLocator(1))
            if not frame:
                ax.axis("off")
    if bar_at is not None:
        add_bar(axs[bar_at[0]][bar_at[1]], dims)


def add_boundary_conditions(ax: axes.Axes, dims: tuple[float, ...], bcs: tuple[float, ...],
                            clr: tuple[str, str] | str="black"):
    """Label the top and bottom terminals with their temperature and voltage."""
    R = dims[2]
    Teq, dT, dV = bcs
    top, bottom = (clr, clr) if isinstance(clr, str) else clr
    kwargs: dict[str, Any] = {"fontweight": "bold", "ha": "left"}
    ax.text(0,   R-0.5,  f"{Teq-dT} K\n{-dV} mV", va="top",    c=top,    **kwargs)
    ax.text(0, -(R-0.5), f"{dV} mV\n{Teq+dT} K",  va="bottom", c=bottom, **kwargs)


def add_bar(ax: axes.Axes, dims: tuple[float,...]):
    """2 μm scale bar below the chamber."""
    ax.set_clip_on(False)
    a, _, R, d = dims
    x, y, length = 2*(a+R)-d-0.2, a-R, 2
    ax.hlines(y, x-length, x, linewidth=2, color="k")
    ax.annotate(f"{length} μm", (x, y-0.3), ha="right", va="top")


def add_probes(ax: axes.Axes, dims, probe, labels=True):
    """
    Outline the two temperature probes on a device panel: probe is ((x0, y0), radius) in solution coordinates,
    giving probe A (thistle) centred at (x0, y0) and probe B (beige) at its mirror image (x0, -y0). With labels,
    the letters A and B are written at their centres. Positions are shifted by a, because density_plot shifts the
    x axis.
    """
    (x0, y0), r = probe
    a = dims[0]
    for sign, colour, label in ((1, "thistle", "A"), (-1, "beige", "B")):
        ax.add_artist(Arc((x0 + a, sign*y0), 2*r, 2*r, ec=colour, lw=0.5, alpha=1, zorder=5))
        if labels:
            ax.text(x0 + a, sign*y0, f"$\\mathbf{{{label}}}$", ha="center", va="center", c="w", fontsize=5, zorder=6)


# ---other panels---
def inversion_plot(ax: axes.Axes, dims, dVs, datas):
    """Temperature inversion (mK) vs terminal voltage; datas[i] = (x, y, T) for dVs[i]."""
    inversion = np.empty_like(dVs, dtype=float)
    std = np.empty_like(dVs, dtype=float)

    for it, (x, y, T) in enumerate(datas):
        inversion[it] = temperature_inversion(x, y, T, dims[0])
        std[it] = np.sqrt(np.std(T[(x > dims[0]) & (y > 0)])**2 + np.std(T[(x > dims[0]) & (y < 0)])**2)  # type:ignore
    inversion *= 1000
    std *= 1000

    xs = np.linspace(min(dVs), max(dVs))
    top_line = CubicSpline(dVs, inversion+std)(xs)
    mid_line = CubicSpline(dVs, inversion)(xs)
    bot_line = CubicSpline(dVs, inversion-std)(xs)

    ax.scatter(dVs, inversion, color=c_cyan)
    ax.fill_between(xs, top_line, bot_line, alpha=0.3, color=c_cyan, zorder=2) # type: ignore
    ax.plot(xs, mid_line, color=c_cyan)
    ax.set_xlim(left=-6, right=6)
    ax.set_xlabel("$\\Delta$V [mV]")
    ax.set_ylabel("T inversion [mK]")
    ax.annotate("ph only", (2.6, 1.4), color=c_red)

    ax.xaxis.set_major_locator(ticker.MultipleLocator(3))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(1))

    ax.hlines(1.8, -10, 10, colors=c_red, linestyles="dashed", linewidth=1) # type: ignore


def setup_sketch(plot_ax: axes.Axes, dims, probe_dims):
    a, b, R, d = dims
    shift = 2 * a + R - d
    viscB = 0.02 * R
    yp = (R**2 - (shift - 2*a)**2)**0.5
    ends = 2*a

    xc, yc, rc = probe_dims

    sig1  = Circle((shift, 0), R,       color=c_green)
    circ  = Circle((shift, 0), R-viscB, color=c_yellow)
    probe = Circle((xc,   yc), rc,      facecolor="none", edgecolor="black", zorder=3)
    sig2    = Rectangle((0,-b),       2*a,         2*b, color=c_green)
    rect    = Rectangle((viscB,-b), 2*(a-viscB), 2*b, color=c_yellow)
    opening = Rectangle((a,-3*yp/4), 2*a, 3/2*yp, color=c_yellow)
    up      = Rectangle((0,b),        2*a, ends, color=c_blue)
    down    = Rectangle((0,-b-ends),  2*a, ends, color=c_red)
    for patch in sig1, sig2, probe, circ, rect, up, down, opening:
        plot_ax.add_patch(patch)

    plot_ax.set_xlim((-viscB, shift+R+viscB))
    plot_ax.set_ylim((-R*1.01, R*1.01))

    plot_ax.tick_params(which="both", top=False, right=False)
    plot_ax.tick_params(which="minor", bottom=False, left=False)

    plot_ax.spines["left"].set_position("zero")
    plot_ax.spines["bottom"].set_position("center")
    plot_ax.spines["right"].set_visible(False)
    plot_ax.spines["top"].set_visible(False)

    plot_ax.annotate("$x\\ [\\mathrm{\\mu m}]$", (9, 0.7))
    plot_ax.annotate("$y\\ [\\mathrm{\\mu m}]$", (0.5, 5.5))
    plot_ax.annotate("probe", (xc+rc*3**0.5/2, yc+rc/2), (4, 2.5), arrowprops={"width": 0.4, "headwidth": 3, "color": "k", "headlength": 3})
    plot_ax.scatter(xc, yc, marker="x", s=10, color="k", linewidths=1)

    plot_ax.set_aspect(1)
    plot_ax.set_xticks(np.arange(2, 14, 2))
    plot_ax.set_yticks(np.arange(-6, 8, 2))


# ---geometry outline---
def _tunnel_chamber_outline(a: float, b: float, R: float, d: float, t: float = 0.):
    """
    Rectangle vertices and chamber-arc parameters for the union of an inset
    rectangle (inset by t on every side) and an inset circle (radius R-t,
    same centre), in shifted (xp) plotting coordinates. Returns
    (verts, arc): verts is a list of (x, y) tuples for a Path from near-O,
    around the four rectangle corners, to near-O'; arc is
    (center, diameter, theta1_deg, theta2_deg) for a matplotlib Arc from
    near-O to near-O' the other way, through the tunnel bore. Kept as two
    separate primitives -- rather than one path mixing straight and curved
    segments -- because matplotlib renders a visible join artifact where a
    straight segment meets a curve at a sharp angle. At t=0 the two meet
    exactly at O and O'; for t>0 the shared vertex at each of O, O' splits
    into two points straddling the original, with the rectangle path
    visiting both and the Arc's angle derived from the same split point.
    """
    shift = 2*a + R - d
    Rc = R - t
    rx0, rx1 = t, 2*a - t
    ry0, ry1 = -(b - t), b - t
    opening = np.sqrt(R**2 - (R - d)**2)
    xO, yO = 2*a, opening

    verts = [
        (xO + t, yO - t), (xO - t, yO - t),
        (rx1, ry1), (rx0, ry1),
        (rx0, ry0), (rx1, ry0),
        (xO - t, -(yO - t)), (xO + t, -(yO - t))
    ]
    if t == 0.:
        verts = verts[1:-1]

    theta = np.arctan2(yO - t, (xO + t) - shift)
    arc = ((shift, 0.), 2*Rc, np.degrees(-theta), np.degrees(theta))
    return verts, arc


def _interior_arcs(cx: float, cy: float, r: float, a: float, b: float, R: float, d: float):
    """
    Angular ranges (theta1, theta2 in degrees, for a matplotlib Arc centred
    at (cx, cy) with radius r) covering the portion(s) of that circle lying
    inside the chamber+tunnel union -- the exact crossing angles, replacing
    a NaN-masked numerical sample. (cx, cy) is assumed to sit on the
    rectangle's right edge x=2a, as O and O' do, with r small enough that
    the circle only crosses that edge and not the rectangle's other three
    -- true for any physically-realistic tunnel neck.
    """
    shift = 2*a + R - d
    dx, dy = shift - cx, -cy
    dist = np.hypot(dx, dy)
    a_ = (dist**2 + r**2 - R**2) / (2*dist)
    h = np.sqrt(max(r**2 - a_**2, 0.))
    mx, my = cx + a_*dx/dist, cy + a_*dy/dist
    ux, uy = -dy/dist, dx/dist
    crossings = [np.arctan2(my + s*h*uy - cy, mx + s*h*ux - cx) for s in (1., -1.)]

    cands = sorted(th % (2*np.pi) for th in (*crossings, np.pi/2, -np.pi/2))
    n = len(cands)
    seq = cands + [c + 2*np.pi for c in cands] + [cands[0] + 4*np.pi]

    def inside(th0, th1):
        mid = (th0 + th1) / 2
        x, y = cx + r*np.cos(mid), cy + r*np.sin(mid)
        return (0 <= x <= 2*a and -b <= y <= b) or ((x - shift)**2 + y**2 <= R**2)

    flags = [inside(seq[i], seq[i+1]) for i in range(2*n)]
    if all(flags[:n]):
        return [(np.degrees(cands[0]), np.degrees(cands[0]) + 360.)]

    start = next(i for i in range(n) if not flags[i])
    arcs, cur = [], None
    for k in range(start, start + n + 1):
        if flags[k] and cur is None:
            cur = seq[k]
        if not flags[k] and cur is not None:
            arcs.append((np.degrees(cur), np.degrees(seq[k])))
            cur = None
    return arcs


def plot_geometry_outline(ax: axes.Axes, dims: tuple[float, ...], inset: float = 0.1,
                           lw_outer: float = 1.5, lw_inner: float = 0.75, label_offset: float | None = None):
    """
    Draw the tunnel-chamber outline (dims = (a, b, R, d)) onto ax: the true
    union boundary in black, a thin copy in red moved inwards by inset (in the
    same units as dims, i.e. μm), and red arcs (clipped to the geometry's
    interior) centred on the two points O, O' where the circle and rectangle
    boundaries meet, with half the radius of the opening (the distance from
    O to the axis). Everything is drawn with Path, PathPatch and Arc patches
    rather than ax.plot, so no two differently-shaped segments (straight vs
    curved) ever share a line join.
    """
    a, b, R, d = dims
    opening = np.sqrt(R**2 - (R-d)**2)
    arc_radius = opening / 2
    if label_offset is None:
        label_offset = 0.04 * R

    line_offset = inset

    def add_outline(a_, b_, R_, d_, t_, color, lw):
        verts, (arc_c, arc_d, th1, th2) = _tunnel_chamber_outline(a_, b_, R_, d_, t_)
        ax.add_patch(PathPatch(Path(verts), fill=False, edgecolor=color, lw=lw, zorder=2))
        ax.add_patch(Arc(arc_c, arc_d, arc_d, theta1=th1, theta2=th2, color=color, lw=lw, zorder=2))

    add_outline(a, b, R, d, 0., "black", lw_outer)
    add_outline(a, b, R, d, line_offset, c_red, lw_inner)

    O, Op = (2*a, opening), (2*a, -opening)
    for (cx, cy), label, va in ((O, "O", "bottom"), (Op, "O'", "top")):
        for th1, th2 in _interior_arcs(cx, cy, arc_radius, a, b, R, d):
            ax.add_patch(
                Arc((cx, cy), 2*arc_radius, 2*arc_radius, theta1=th1, theta2=th2,
                color=c_red, lw=lw_inner, zorder=1)
            )
        ax.plot(cx, cy, "o", color="black", ms=1, zorder=3)
        ax.annotate(label, (cx, cy), (cx + label_offset, cy + label_offset * np.sign(cy)),
                    color="black", ha="left", va=va, zorder=3)

    ax.set_aspect("equal")
