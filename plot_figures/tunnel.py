"""
The tunnel-chamber geometry (a tunnel of half-width b and half-length a opening into a circular chamber of
radius R, overlapping it by d): its Geometry class, the drawing and analysis that only make sense for it, and
its figures. Each figure function builds, saves and returns one figure.

Coordinates: solutions are loaded in the plotting frame, where the tunnel spans 0 <= x <= 2a and the chamber
centre is at (2a + R - d, 0); the solver's frame is shifted by -a (its tunnel starts at x = -a). Only
get_mask, Tunnel.mask and Tunnel.fill_regions take solver coordinates (they are applied while loading).

Generic building blocks are elsewhere: data handling in postprocessing.py, the loader in geometry.py,
panels and device grids in panels.py, streamline tools in streamlines.py.
"""
import dataclasses
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import matplotlib.pyplot as plt
import numpy as np
import panels
import postprocessing
from colorbar import cmap_norm_levels
from geometry import Geometry, load_solution
from matplotlib import axes, ticker
from matplotlib.patches import Arc, Circle, PathPatch, Rectangle
from matplotlib.path import Path
from panels import c_blue, c_cyan, c_green, c_red, c_yellow, device_grid
from postprocessing import in_circle, in_rect, probe_average, solution_files
from scipy.interpolate import CubicSpline
from streamlines import add_arrowheads, fieldType, rolling_average, trapezoid_integrate

STYLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "publication.mplstyle")


# ---geometry---
def get_mask(dims, x, y, eps=0.):
    """True outside the device; dims = (a, b, R, d), x and y in the solver's frame (tunnel from x = -a)."""
    a, b, R, d = dims
    opening = np.sqrt(R**2 - (R-d)**2)
    return ~(
        in_rect(x, y, (-a, -b), (a, b), 0) |
        in_circle(x, y, (a+R-d, 0), R, eps) |
        in_rect(x, y, (a-d, -opening), (a-2*eps, opening))
    )


@dataclass(frozen=True)
class Tunnel(Geometry):
    a: float = 0.5
    b: float = 1.25
    R: float = 6
    d: float = 0.01
    mask_eps: ClassVar[float] = -2e-3
    default_nlines: ClassVar[tuple[int, int]] = (2, 3)  # (tunnel, chamber)

    @property
    def dims(self) -> tuple[float, float, float, float]:
        return self.a, self.b, self.R, self.d

    @property
    def x_offset(self) -> float:
        return self.a

    def extent(self):
        return (0., -self.R), (2*self.a + 2*self.R - self.d, self.R)

    def mask(self, x, y, eps=None):
        return get_mask(self.dims, x, y, self.mask_eps if eps is None else eps)

    def fill_regions(self, x, y):
        # the tunnel and the chamber are filled separately (solver frame: the chamber is x > a)
        chamber = x[:, 0] > self.a
        return [chamber, ~chamber]

    def reference_region(self, x, y):
        """The chamber, x > 2a in the plotting frame."""
        return x > 2*self.a

    def chamber_centre(self) -> tuple[float, float]:
        return 2*self.a + self.R - self.d, 0.

    def keep_arrow(self, px, py):
        """Arrowheads are dropped near the tunnel mouth (x < 2.5a) and close to the chamber wall."""
        cx, _ = self.chamber_centre()
        return ~(px < 2.5 * self.a) & ~((px - cx)**2 + py**2 > (0.95*self.R)**2)

    def streamplot(self, ax, x, y, ux, uy, *, nlines=None, color="black", line_scale=1.0, smooth: bool|int=True, **kwargs):
        """See solenoidal_streamplot; nlines = (tunnel, chamber), and kwargs are its other options (angles, p1, ...)."""
        return solenoidal_streamplot(ax, (x, y, ux, uy), self,
                                     nlines=self.default_nlines if nlines is None else nlines,
                                     color=color, line_scale=line_scale, smooth=smooth, **kwargs)

    def add_scale_bar(self, ax):
        add_bar(ax, self)

    def add_outline(self, ax, **kwargs):
        plot_geometry_outline(ax, self, **kwargs)

    def add_boundary_conditions(self, ax, bcs, **kwargs):
        add_boundary_conditions(ax, self, bcs, **kwargs)


def as_tunnel(geometry) -> Tunnel:
    """A Tunnel from a Tunnel or a dims tuple (a, b, R, d)."""
    return geometry if isinstance(geometry, Tunnel) else Tunnel(*geometry)


# ---analysis (plotting frame)---
def temperature_inversion(x, y, T, tunnel: Tunnel):
    """Hottest point above the axis minus the coldest point below it, in the chamber, in the units of T."""
    chamber = tunnel.reference_region(x, y)
    return np.max(T[chamber & (y > 0)]) - np.min(T[chamber & (y < 0)])


def print_inversion(label, x, y, T, tunnel: Tunnel):
    """Print the temperature inversion in mK and return it."""
    inversion = temperature_inversion(x, y, T, tunnel) * 1000
    print(f"{label}: inversion = {inversion:.3f} mK")
    return inversion


def polar_probe(tunnel: Tunnel, distance: float, angle: float, radius: float) -> tuple[tuple[float, float], float]:
    """
    The probe ((x0, y0), radius) whose upper centre (probe A) lies the given distance (μm) from the chamber centre,
    at the given angle (degrees) from the axis, measured towards the tunnel. Probe B is its mirror image below the axis.
    """
    cx, cy = tunnel.chamber_centre()
    theta = np.radians(angle)
    return (cx - distance * np.cos(theta), cy + distance * np.sin(theta)), radius


def print_probe_inversion(label, x, y, T, probe) -> float:
    """Print the probe-averaged temperatures and their difference (the inversion) in mK, and return the inversion in mK."""
    (x0, y0), radius = probe
    av_a, av_b = (probe_average(x, y, T, (x0, s*y0), radius) for s in (1, -1))
    inversion = (av_a - av_b) * 1000
    print(f"{label}: <T>_A = {av_a:.6f} K, <T>_B = {av_b:.6f} K, inversion = {inversion:.3f} mK "
          f"(probes of radius {radius} μm at (x, y) = ({x0:.2f}, ±{y0:.2f}) μm)")
    return inversion


# ---decorations---
def add_boundary_conditions(ax: axes.Axes, tunnel: Tunnel, bcs: tuple[float, ...],
                            clr: tuple[str, str] | str="black"):
    """Label the top and bottom terminals with their temperature and voltage."""
    R = tunnel.R
    Teq, dT, dV = bcs
    top, bottom = (clr, clr) if isinstance(clr, str) else clr
    kwargs: dict[str, Any] = {"fontweight": "bold", "ha": "left"}
    ax.text(0,   R-0.5,  f"{Teq-dT} K\n{-dV} mV", va="top",    c=top,    **kwargs)
    ax.text(0, -(R-0.5), f"{dV} mV\n{Teq+dT} K",  va="bottom", c=bottom, **kwargs)


def add_bar(ax: axes.Axes, tunnel: Tunnel):
    """2 μm scale bar below the chamber."""
    ax.set_clip_on(False)
    a, _, R, d = as_tunnel(tunnel).dims
    x, y, length = 2*(a+R)-d-0.2, a-R, 2
    ax.hlines(y, x-length, x, linewidth=2, color="k")
    ax.annotate(f"{length} μm", (x, y-0.3), ha="right", va="top")


def add_probes(ax: axes.Axes, probe, labels=True):
    """
    Outline the two temperature probes on a device panel: probe is ((x0, y0), radius), giving probe A (thistle)
    centred at (x0, y0) and probe B (beige) at its mirror image (x0, -y0). With labels, the letters A and B are
    written at their centres.
    """
    (x0, y0), r = probe
    for sign, colour, label in ((1, "thistle", "A"), (-1, "beige", "B")):
        ax.add_artist(Arc((x0, sign*y0), 2*r, 2*r, ec=colour, lw=0.5, alpha=1, zorder=5))
        if labels:
            ax.text(x0, sign*y0, f"$\\mathbf{{{label}}}$", ha="center", va="center", c="w", fontsize=5, zorder=6)


# ---other panels---
def inversion_plot(ax: axes.Axes, tunnel: Tunnel, dVs, datas):
    """Temperature inversion (mK) vs terminal voltage; datas[i] = (x, y, T) for dVs[i]."""
    tunnel = as_tunnel(tunnel)
    inversion = np.empty_like(dVs, dtype=float)
    std = np.empty_like(dVs, dtype=float)

    for it, (x, y, T) in enumerate(datas):
        chamber = tunnel.reference_region(x, y)
        inversion[it] = temperature_inversion(x, y, T, tunnel)
        std[it] = np.sqrt(np.std(T[chamber & (y > 0)])**2 + np.std(T[chamber & (y < 0)])**2)  # type:ignore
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


def setup_sketch(plot_ax: axes.Axes, tunnel: Tunnel, probe_dims):
    a, b, R, d = as_tunnel(tunnel).dims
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
    same centre), in plotting coordinates. Returns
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


def plot_geometry_outline(ax: axes.Axes, tunnel: Tunnel, inset: float = 0.1,
                          lw_outer: float = 1.5, lw_inner: float = 0.75, label_offset: float | None = None):
    """
    Draw the tunnel-chamber outline onto ax: the true union boundary in black, a thin copy in red moved
    inwards by inset (in μm), and red arcs (clipped to the geometry's interior) centred on the two points O, O'
    where the circle and rectangle boundaries meet, with half the radius of the opening (the distance from
    O to the axis). Everything is drawn with Path, PathPatch and Arc patches rather than ax.plot, so no two
    differently-shaped segments (straight vs curved) ever share a line join.
    """
    a, b, R, d = as_tunnel(tunnel).dims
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


# ---streamlines---
def tunnel_chamber_symmetrize(qx: fieldType, qy: fieldType) -> tuple[fieldType, ...]:
    return (qx - qx[:, ::-1])/2, (qy + qy[:, ::-1])/2


def _small_vortex_levels(xs, psi0, ext_indices, tunnel: Tunnel, nlines, max_width=1.0, arc_reach=0.85, loop_reach=0.9):
    """
    Streamline levels for a vortex that does not fill the chamber, or None if it does.

    psi0 is psi along the chamber axis (y = 0) and xs the matching x coordinates (plotting frame).
    The vortex is the region around the extremum of psi (at index ext) that is bounded by the
    contour through the wall, psi_wall. Its width along the axis is the distance between the
    wall and the point left of the extremum where psi falls back to psi_wall. It counts as
    small if this width is below max_width * R.

    Levelling the streamlines evenly in psi crowds them around the vortex centre, because
    psi is quadratic there and the vortex is a weak ripple on an otherwise flat psi.
    Instead, the levels are chosen so that the widths of the loops along the axis (from
    their left to their right crossing) are evenly spaced between zero and the full vortex
    width (the outermost reaching loop_reach of it), which keeps the loops evenly spaced and
    spreads them over the whole vortex.

    In the rest of the chamber psi is almost flat, so a further nlines levels are taken at
    psi evenly spaced in x from the tunnel mouth to arc_reach (a fraction) of the way to the
    left edge of the vortex. These are arcs leaving the mouth and spreading over the left half
    of the chamber. Pushing arc_reach towards 1 closes the gap to the vortex loops, but the
    outermost arc then flattens against the chamber wall.
    """
    a, R = tunnel.a, tunnel.R
    psi0 = np.ma.masked_invalid(psi0)
    ext = ext_indices[np.argmax(np.abs(psi0[ext_indices]))]
    valid = (~np.ma.getmaskarray(psi0)).nonzero()[0]
    wall = valid[-1]
    sign = np.sign(psi0[ext])
    # sign * psi rises from the tunnel to the extremum (made strictly increasing for interpolation)
    rise = np.maximum.accumulate(sign * psi0[:ext + 1].filled(-np.inf))
    left = np.searchsorted(rise, sign * psi0[wall], side="right") - 1
    width = xs[wall] - xs[max(left, 0)]
    print(f"Vortex: centre x = {xs[ext]:.2f}, width = {width:.2f}, R = {R}")
    if width >= max_width * R:
        return None

    # loop through the point i right of the extremum: its width, and the level it sits at
    right = np.arange(ext, wall + 1)
    first = np.nonzero(np.isfinite(rise))[0][0]
    x_left = np.interp(sign * psi0[right], rise[first:], xs[first:ext + 1])
    widths = xs[right] - x_left
    targets = loop_reach * width * np.arange(1, nlines + 1) / nlines
    idx = right[np.argmin(np.abs(widths[:, np.newaxis] - targets), axis=0)]
    mouth = np.searchsorted(xs, 2*a)
    # the arcs end a little short of the vortex edge: further out the contours hug the chamber wall
    x_arcs = np.linspace(xs[mouth], xs[mouth] + arc_reach * (xs[left] - xs[mouth]), nlines + 1)[1:]
    idx_left = np.searchsorted(xs, x_arcs)
    return np.sort(np.concatenate((psi0[idx], psi0[idx_left])))


def solenoidal_streamplot(
    ax: axes.Axes,
    data: Sequence[fieldType],
    tunnel: Tunnel,
    integration_method: Callable[..., np.ma.MaskedArray]=trapezoid_integrate,
    smooth: bool | int=True,
    line_scale: float=1,
    angles=None,
    p1=85,
    nlines: tuple[int, int] = (2, 3),
    color="black"
):
    """
    Streamlines of the flux data = (x, y, ux, uy) in the tunnel geometry (plotting frame): ntunnel lines through
    the tunnel and nchamber lines in the chamber (nlines = (ntunnel, nchamber)), with arrowheads.
    """
    tunnel = as_tunnel(tunnel)
    x, y, ux, uy = data
    ux, uy = tunnel_chamber_symmetrize(ux, uy)

    # confusingly, bool is instance of int
    if not isinstance(smooth, int):
        raise TypeError

    if (isinstance(smooth, bool) and smooth) or type(smooth) is int:
        radius = smooth if type(smooth) is int else 4  # arbitrary default
        assert type(radius) is int
        print(f"{radius=}")
        ux = rolling_average(ux, radius)
        uy = rolling_average(uy, radius)

    if angles is None:
        angles = np.array([np.pi, 0, -np.pi])/2

    psi = integration_method(x, y, ux, uy, tunnel.dims)

    # the levels we chose for psi depend on the presence of vortices in the chamber
    # vortices correspond to an extremum of psi in the bulk of the device,
    # i.e. on the y component of the vector field changing sign
    y0_ind = x.shape[1]//2
    ext_indices: np.ndarray = (uy[1:, y0_ind]*uy[:-1, y0_ind] < 0).nonzero()[0]
    print(ext_indices, uy.shape)
    if ext_indices.size > 0:
        ext_indices: np.ndarray = ext_indices[(ext_indices > 10) & (ext_indices < uy.shape[0] - 10)]
        vortices = ext_indices.shape != (0,)
    else:
        vortices = False
    # fix the contour spacing to make sure we have lines on the far side of the chamber
    x1_ind = p1 * x.shape[0] // 100

    # determine the tunnel levels first, then the chamber ones
    ntunnel, nchamber = nlines
    lvls_tunnel = np.linspace(psi[x1_ind, y0_ind], psi[0, y0_ind], ntunnel+1, endpoint=False)[1:]
    small_vortex_lvls = _small_vortex_levels(x[:, y0_ind], psi[:, y0_ind], ext_indices, tunnel, nchamber) if vortices else None
    if vortices:
        end = np.min(psi[:, y0_ind]) if psi[x1_ind, y0_ind] < 0 else np.max(psi[:, y0_ind])
    else:
        end = lvls_tunnel[0]
    lvls_chamber = np.linspace(psi[x1_ind, y0_ind], end, nchamber, endpoint=False)
    print("Spacing:", lvls_chamber[1] - lvls_chamber[0])
    if small_vortex_lvls is not None:
        lvls_chamber = small_vortex_lvls
    elif not vortices:
        lvls_chamber = psi[np.linspace(100, x1_ind, nchamber + 1, dtype=int)[1:], y0_ind]
    lvls_chamber = np.sort(lvls_chamber)
    lvls_tunnel = np.sort(lvls_tunnel)

    # special case for plotting VHE results which have J = 0
    # in this case, streamlines are undefined, so we don't draw them
    if np.all(lvls_tunnel == 0) or np.all(lvls_chamber == 0):
        return

    q = np.stack((ux, uy), axis=-1)
    arrow_kwargs = {"arrowlength": line_scale*0.1, "keep": tunnel.keep_arrow, "vertical_lines": True, "angles": angles}
    qset = ax.contour(x, y, psi, levels=lvls_tunnel, linewidths=line_scale, colors=color, linestyles="solid")
    add_arrowheads(qset, x[:, 0], y[0, :], q, **arrow_kwargs)
    qset = ax.contour(x, y, psi, levels=lvls_chamber, linewidths=line_scale, colors=color, linestyles="solid")
    add_arrowheads(qset, x[:, 0], y[0, :], q, **arrow_kwargs)


# ---device figures built on device_grid---
# Every figure takes the geometry as a Tunnel or as a dims tuple (a, b, R, d).
def vte_vs_dte(path, geometry, bcs, draft=False, savepath="vte_vs_dte.svg"):
    tunnel = as_tunnel(geometry)
    _, dT, dV = bcs
    files = [solution_files(path, "bifluid", dT, dV, 0, 0), solution_files(path, "diffusive", dT, dV)]
    fig, axs = device_grid(files, tunnel, bcs, draft=draft)
    add_boundary_conditions(axs[0][1], tunnel, bcs)
    axs[0][1].set_title("VTE")
    axs[0][2].set_title("DTE")
    fig.savefig(savepath, dpi=1000)
    return fig, axs


def figure_4(geometry, bcs, draft=False, savepath="figure.png"):
    tunnel = as_tunnel(geometry)
    _, dT, dV = bcs
    el, hole = "graphite/strongElDoped", "graphite/weakHoleDoped"
    files = [solution_files(el, "bifluid", dT, dV, 0, 0), solution_files(hole, "bifluid", dT, dV, 0, 0), solution_files(el, "diffusive", dT, dV)]
    fig, axs = device_grid(files, tunnel, bcs, draft=draft)
    fig.savefig(savepath, dpi=1000)
    return fig, axs


def dte_figure(geometry, bcs, draft=False, savepath="figure.png"):
    tunnel = as_tunnel(geometry)
    _, dT, dV = bcs
    runs = ("graphite/strongElDoped", "graphite/weakHoleDoped")
    files = [solution_files(run, "diffusive", dT, dV) for run in runs]
    fig, axs = device_grid(files, tunnel, bcs, draft=draft, lines=((2, 3), (1, 2)))
    fig.savefig(savepath, dpi=1000)
    return fig, axs


CONVERGENCE_RUNS = (
    ("runs/convergenceTest/351xk-27xq", "351xk-27xq"),
    ("runs/convergenceTest/405xk-27xq", "405xk-27xq"),
)


def convergence_test(geometry, bcs, draft=False, savepath="convergence_test.svg",
                     probe_distance=5.5, probe_angle=20., probe_radius=0.5, runs=CONVERGENCE_RUNS, colour_bcs=None):
    """
    Compare the bifluid VTE solution with boundary conditions bcs = (Teq, dT, dV) for several runs, one column each.
    runs is a sequence of (run directory, column title); by default the two convergenceTest runs (351xk-27xq,
    405xk-27xq). The colour scales are centred on the chamber averages of each run's solution for colour_bcs
    (default bcs), so figures made for different bcs can share exactly the same colour bars.
    The temperature inversion is the difference between the temperatures averaged over two finite-size probes,
    A above and B below the axis, which are outlined on the temperature panels. Probe A is centred probe_distance
    (μm) from the chamber centre, probe_angle degrees from the axis towards the tunnel, and B is its mirror image
    (see polar_probe). The inversion is printed below each column, in mK, and the two averages are
    printed to the console.
    """
    tunnel = as_tunnel(geometry)
    probe = polar_probe(tunnel, probe_distance, probe_angle, probe_radius)
    _, dT, dV = bcs
    sols = [load_solution(solution_files(f"{run}", "bifluid", dT, dV, 0, 0), tunnel) for run, _ in runs]
    colour_bcs = bcs if colour_bcs is None else colour_bcs
    colour_sols = sols if colour_bcs == bcs else [
        load_solution(solution_files(f"{run}", "bifluid", colour_bcs[1], colour_bcs[2], 0, 0), tunnel) for run, _ in runs
    ]
    centers = [(tunnel.reference_mean(s.x, s.y, s.T), tunnel.reference_mean(s.x, s.y, s.V)) for s in colour_sols]
    fig, axs = device_grid(sols, tunnel, colour_bcs, draft=draft, centers=centers)

    for col, ((_, title), sol) in enumerate(zip(runs, sols), start=1):
        inversion = print_probe_inversion(title, sol.x, sol.y, sol.T, probe)
        add_probes(axs[0][col], probe)
        axs[0][col].set_title(title, size="medium")
        add_boundary_conditions(axs[0][col], tunnel, bcs)
        axs[1][col].text(0.5, -0.08, f"{inversion:.3f}", transform=axs[1][col].transAxes, ha="center", va="top")
    axs[1][0].text(0.0, -0.08, "$\\Delta T_{inv}$ [mK]", transform=axs[1][0].transAxes, ha="left", va="top")

    fig.savefig(savepath, bbox_inches="tight")
    return fig, axs


def vte_only(path, geometry, bcs, draft=False, savepath=None):
    """Single VTE solution from the results directory path; saved as vte_only_<run name>.png by default."""
    tunnel = as_tunnel(geometry)
    _, dT, dV = bcs
    run = os.path.basename(os.path.dirname(os.path.normpath(path)))
    sol = load_solution(solution_files(path, "bifluid", dT, dV, 0, 0), tunnel)
    print_inversion(run, sol.x, sol.y, sol.T, tunnel)

    fig, axs = device_grid([sol], tunnel, bcs, draft=draft, figsize=(3.5, 5),
                           volt_scale=panels.VOLT_NARROW, volt_shift=False, volt_cbar_indices=((0, 7), (1, 6)))
    add_boundary_conditions(axs[0][1], tunnel, bcs)

    fig.savefig(savepath or f"vte_only_{run}.png", dpi=500)
    return fig, axs


def single_fluid_vs_bifluid(geometry, bcs: tuple[float, ...], savepath="single-fluid-v3.png"):
    tunnel = as_tunnel(geometry)
    _, dT, dV = bcs
    el, hole = "graphite/weakElDoped", "graphite/weakHoleDoped"
    single = lambda run: solution_files(run, "mixed", dT, dV, u0=0)
    bifluid = lambda run: solution_files(run, "bifluid", dT, dV, 0, 0)
    vhe = tuple(os.path.join("graphiteVHE", f"{prefix}dT-{dT}K-U-0.npy") for prefix in ("", "Q-", "J-"))
    fig, axs = device_grid([single(el), single(hole), bifluid(el), bifluid(hole), vhe], tunnel, bcs, rows=("heat",))

    titles = (
        "$\\mathbf{a})$ single fluid VTE, e$^-$ doped",
        "$\\mathbf{b})$ single fluid VTE, h$^+$ doped",
        "$\\mathbf{c})$ bifluid VTE, e$^-$ doped",
        "$\\mathbf{d})$ bifluid VTE, h$^+$ doped",
        "$\\mathbf{e})$ VHE, undoped",
    )
    for ax, title in zip(axs[0][1:], titles):
        ax.set_title(title, size="medium")
        add_boundary_conditions(ax, tunnel, bcs)

    fig.savefig(savepath, dpi=400)
    return fig, axs


def no_momentum_dissipation(geometry, bcs: tuple[float, ...], savepath=None):
    tunnel = as_tunnel(geometry)
    _, dT, dV = bcs
    el, hole = (solution_files(f"noMomentumDissipation/{doping}", "bifluid", dT, dV, 0, 0) for doping in ("strongElDoped", "weakHoleDoped"))
    fig, axs = device_grid([el, hole], tunnel, bcs)

    titles = (
        "$\\mathbf{a})$ e$^-$ doped",
        "$\\mathbf{b})$ h$^+$ doped"
    )
    for ax, title in zip(axs[0][1:], titles):
        ax.set_title(title, size="medium")
        add_boundary_conditions(ax, tunnel, bcs)

    if savepath is not None:
        fig.savefig(savepath, dpi=400)
    return fig, axs


# ---device figures with their own layout---
def voltage_control_figure(path, geometry, Teq, dT, fig_dVs, inv_dVs, draft=False, frame=True, savepath="inversion.svg"):
    """
    Heat (top) and charge (bottom) panels for each dV in fig_dVs, each superposed on the dV = 0
    solution, plus the temperature inversion vs dV for inv_dVs in the right-hand column.
    """
    tunnel = as_tunnel(geometry)
    ncols = len(fig_dVs) + 2
    fig = plt.figure(figsize=(12, 5.2*11/10), layout="compressed")
    gridspec = fig.add_gridspec(2, ncols, width_ratios=(1,) + (2.5,)*len(fig_dVs) + (3,), hspace=0.1, wspace=0.1)
    axs = [[fig.add_subplot(gridspec[row, col]) for col in range(1, ncols-1)] for row in range(2)]
    delta = panels.delta_t*dT/12.5

    base = load_solution(solution_files(path, "bifluid", dT, 0), tunnel)
    for col, dV in enumerate(fig_dVs):
        sol = load_solution(solution_files(path, "bifluid", dT, dV), tunnel)
        # colour scales are centred on the dV solution alone, before superposing the dV = 0 one
        avT, avV = tunnel.reference_mean(sol.x, sol.y, sol.T), tunnel.reference_mean(sol.x, sol.y, sol.V)
        sol = dataclasses.replace(
            sol, T=sol.T + base.T - Teq, V=sol.V + base.V,
            qx=sol.qx + base.qx, qy=sol.qy + base.qy, jx=sol.jx + base.jx, jy=sol.jy + base.jy,
        )
        panels.heat_panel(axs[0][col], sol, tunnel, Teq, dT, draft=draft, delta=delta, center=avT)
        panels.charge_panel(axs[1][col], sol, tunnel, draft=draft, center=avV, nclrs=300000000 if dV == 0 else None)
        add_boundary_conditions(axs[0][col], tunnel, (Teq, dT, dV))
    panels.format_device_axes(axs, tunnel, frame=frame)

    ax_inversion = fig.add_subplot(gridspec[:, -1])
    datas = [tunnel.load(solution_files(path, "bifluid", dT, dV)[0], indices=slice(3)) for dV in inv_dVs]
    inversion_plot(ax_inversion, tunnel, inv_dVs, datas)

    ax_cbar_temp = fig.add_subplot(gridspec[0, 0])
    ax_cbar_temp.axis("off")
    panels.temp_colorbar(ax_cbar_temp.inset_axes((3/8, 0, 5/8, 1)), Teq, dT, delta=delta)
    panels.volt_colorbar(fig.add_subplot(gridspec[1, 0]), indices=((0, 11), (1, 10), (3, 8)))

    fig.savefig(savepath, dpi=1000)
    return fig


def single_panel(path, geometry, bcs, draft=False, savepath="single_panel.svg"):
    tunnel = as_tunnel(geometry)
    Teq, dT, dV = bcs
    main, heat, _ = solution_files(path, "bifluid", dT, dV)
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    x, y, T = tunnel.load(main, indices=slice(3))
    qx, qy = tunnel.load(heat, indices=slice(2, 4))
    panels.field_panel(ax, tunnel, x, y, T, (qx, qy), panels.temp_style(Teq, dT, tunnel.reference_mean(x, y, T), draft=draft))
    print_inversion(path, x, y, T, tunnel)
    fig.savefig(savepath)
    return fig


def flow_icon(path, geometry, bcs, kind="heat", savepath=None, line_color="#fff6d8", line_scale=2.0, nlines=(1, 3), draft=False):
    """
    Bare, label-free picture of one flow for use as an icon: the temperature ("heat") or voltage ("charge") field
    of the bifluid solution with bcs = (Teq, dT, dV) in the run path, with its streamlines in line_color and no
    colorbars, text or scale bar. Saved with a transparent background; by default as flow_icon_<kind>.svg.
    """
    tunnel = as_tunnel(geometry)
    if kind not in ("heat", "charge"):
        raise ValueError(f"unknown kind {kind!r}")
    Teq, dT, dV = bcs
    sol = load_solution(solution_files(path, "bifluid", dT, dV, 0, 0), tunnel)
    fig, ax = plt.subplots(1, 1, figsize=(3, 3))
    if kind == "heat":
        style = panels.temp_style(Teq, dT, tunnel.reference_mean(sol.x, sol.y, sol.T), draft=draft)
        panels.density_plot(ax, tunnel, (sol.x, sol.y, sol.T), extend="both", **style)
        flux = (sol.qx, sol.qy)
    else:
        style = panels.volt_style(tunnel.reference_mean(sol.x, sol.y, sol.V), draft=draft)
        panels.density_plot(ax, tunnel, (sol.x, sol.y, sol.V), extend="both", **style)
        flux = (sol.jx, sol.jy)
    tunnel.streamplot(ax, sol.x, sol.y, *flux, smooth=False, line_scale=line_scale, color=line_color, nlines=nlines)
    ax.axis("off")
    fig.savefig(savepath or f"flow_icon_{kind}.svg", bbox_inches="tight", pad_inches=0.02, transparent=True)
    return fig


def no_net_charge_current(path, geometry, bcs, draft=False, savepath="no_net_charge_current.png"):
    """Charge-current streamlines of the dT solution plus the multiple of the dV solution that cancels the net current."""
    tunnel = as_tunnel(geometry)
    a = tunnel.a
    _, dT, dV = bcs
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    data = tunnel.load(solution_files(path, "bifluid", dT, 0, 0, 0)[2], indices=slice(4))
    x, y, jT = data[0], data[1], data[2:4]
    jV = tunnel.load(solution_files(path, "bifluid", 0, dV, 0, 0)[2], indices=slice(2, 4))
    # flux through the tunnel (0 <= x < 2a) across its axis
    jT_flux = np.sum(jT[1, :, 500][x[:, 0] < 2*a])
    jV_flux = np.sum(jV[1, :, 500][x[:, 0] < 2*a])
    scale = - jT_flux/jV_flux
    j = jT + scale * jV
    print(f"voltage multiple for zero net current: {scale}")
    tunnel.streamplot(ax, x, y, j[0], j[1])
    mask = (~get_mask(tunnel.dims, x - a, y)).astype(float)
    ax.contourf(x, y, mask, alpha=0.3, cmap="gray")
    fig.savefig(savepath)
    return fig


def plot_divergence(bcs, geometry, savepath=None):
    tunnel = as_tunnel(geometry)
    _, dT, dV = bcs
    x, y, qx, qy = tunnel.load(solution_files("./graphite/strongElDoped", "bifluid", dT, dV)[2], indices=slice(4))
    div = postprocessing.calculate_divergence(x, y, qx, qy)

    fig, ax = plt.subplots(1, 1)
    panels.density_plot(ax, tunnel, (x, y, div), **cmap_norm_levels(panels.vorticity_colors, panels.vorticity_cvals))
    fig.savefig(savepath or f"div_dT-{dT}K-dV-{dV}mV.png")
    return fig


# ---line plots---
def heat_flux_profile_vs_voltage(path, geometry, dT, dVs, savepath="q.png"):
    """q_y along the axis (plotting frame: the tunnel spans 0 <= x <= 2a) for several dV."""
    tunnel = as_tunnel(geometry)
    fig, ax = plt.subplots(1, 1)

    for dV in dVs:
        x, qy = tunnel.load(solution_files(path, "bifluid", dT, dV)[1], indices=((0, 11),))
        ax.plot(x[200:, 600], qy[200:, 600], label=f"{dV} mV")

    ax.legend()
    ax.hlines(0, 0, 15 + tunnel.a, color="k", zorder=0)
    ax.set_xlim(2 + tunnel.a, 12.5 + tunnel.a)
    ax.set_ylim(top=1e-6)
    fig.savefig(savepath)
    return fig


def test_mean_value_property(geometry, bcs, savepath="mean_value.pdf"):
    """Deviation of the probe-averaged voltage from its value at the probe centre, vs probe radius, for VTE and DTE."""
    tunnel = as_tunnel(geometry)
    _, dT, dV = bcs
    results = "graphite/strongElDoped"
    calcs = (
        (solution_files(results, "bifluid", dT, dV, 0, 0)[0], "VTE", "#D5474D"),
        (solution_files(results, "diffusive", dT, dV)[0], "DTE", "#FFAC27"),
    )

    fig, ax = plt.subplots()

    xc, yc = 200, 700
    x, y = np.empty(1), np.empty(1)  # dummy value
    rs = np.linspace(0, 0.8)
    for path, label, c in calcs:
        x, y, V = tunnel.load(path, indices=((0, 1, 3),))
        V *= 1e6
        Vav = np.empty_like(rs)
        for it, r in enumerate(rs):
            Vav[it] = np.average(V[(x-x[xc,yc])**2 + (y-y[xc,yc])**2 <= r**2])
        ax.plot(rs, Vav-Vav[0], label=label, color=c)

    setup_ax = ax.inset_axes((0.05, 0.45, 0.45, 0.45))
    setup_sketch(setup_ax, tunnel, probe_dims=(x[xc,yc], y[xc,yc], 0.7))

    ax.set_xlim(0, 0.8)
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlabel("probe radius $r_p$ [$\\rm \\mu m$]")
    ax.set_ylabel("$\\langle V_{\\rm eff}\\rangle_{\\rm probe} - V_{\\rm eff}(x_p, y_p)\\ [\\rm \\mu V]$")
    ax.legend(loc=(0.85, 0.13))
    ax.annotate(f"Probe center: $(x_p, y_p) = ({x[xc,yc]:.1f}\\ \\mathrm{{\\mu m}}, {y[xc,yc]:.1f}\\ \\mathrm{{\\mu m}})$", (0.31, 0.05))
    fig.savefig(savepath, dpi=600)
    return fig


if __name__ == "__main__":
    plt.style.use(STYLE)
    _tunnel = Tunnel()
    _bcs = (70, 0.1, -1)
    convergence_test(_tunnel, _bcs)
