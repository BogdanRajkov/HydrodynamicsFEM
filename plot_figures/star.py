"""
The fluid-mixing ("star") geometry of Appendix F (Fig. 7 of the paper), solved with
solve_vte/geometry_star.wl: its Geometry class, its streamlines (a least-squares stream function, as
the two arms make path integration unreliable), and its figures.

Coordinates are those of the solver (no x offset): the wide channel is x in [0, l], y in [-w/2, w/2],
and the two arms meet at the tip (0, 0). dims = ((l, w), (l1, w1, alpha), (l2, w2, beta)), as in
geometry_star.wl. Fluxes are stored in W/um^2 (heat) and A/um^2 (charge); here they are loaded and
plotted in mW/um^2 and mA/um^2 (flux_scale=MILLI).
"""
import os
from dataclasses import dataclass
from typing import Any, ClassVar

import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate
import scipy.sparse
import scipy.sparse.linalg
from colorbar import simple_colorbar
from geometry import Geometry, load_solution
from matplotlib import axes, ticker
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon as PolygonPatch
from matplotlib.path import Path
from postprocessing import Solution, solution_files
from streamlines import smooth_flux

STAR_DIMS = ((3, 2), (5, 1, np.pi / 10), (5, 1, np.pi / 10))
MILLI = 1e3  # W -> mW, A -> mA
SECTION_COLOR = "#ffa91f"
TERMINAL_COLORS = {"upper": "#b07cc6", "lower": "#8a5547", "wide": "#6f9a72"}
STYLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "publication.mplstyle")


# ---geometry---
@dataclass
class Arm:
    pivot: np.ndarray      # end of the inner edge at the junction
    along: np.ndarray      # unit vector from the junction towards the terminal
    across: np.ndarray     # unit vector from the inner edge to the outer edge
    length: float
    width: float

    def corners(self):
        """Inner-edge end, outer-edge end at the terminal (the terminal face runs between them)."""
        p = self.pivot + self.length * self.along
        return p, p + self.width * self.across


def arms(dims) -> tuple[Arm, Arm]:
    (_, w), (l1, w1, a), (l2, w2, b) = dims
    upper = Arm(np.array([0., w/2 - w1]), np.array([-np.cos(a), np.sin(a)]), np.array([np.sin(a), np.cos(a)]), l1, w1)
    lower = Arm(np.array([0., w2 - w/2]), np.array([-np.cos(b), -np.sin(b)]), np.array([np.sin(b), -np.cos(b)]), l2, w2)
    return upper, lower


def tip(dims) -> np.ndarray:
    upper, lower = arms(dims)
    if not np.allclose(upper.pivot, lower.pivot):
        raise NotImplementedError("the arms must meet at a single tip (w1 + w2 == w)")
    return upper.pivot


def _outer_junction(arm: Arm, y_edge: float) -> np.ndarray:
    """Where the outer edge of an arm meets the top/bottom edge (y = y_edge) of the wide channel."""
    start = arm.pivot + arm.width * arm.across
    t = (y_edge - start[1]) / arm.along[1]
    return start + t * arm.along


def outline(dims) -> np.ndarray:
    """Vertices of the device boundary, counter-clockwise from the tip (closed: last == first)."""
    (l, w), _, _ = dims
    upper, lower = arms(dims)
    t0 = tip(dims)
    lo_in, lo_out = lower.corners()
    up_in, up_out = upper.corners()
    return np.array([t0, lo_in, lo_out, _outer_junction(lower, -w/2), (l, -w/2), (l, w/2),
                     _outer_junction(upper, w/2), up_out, up_in, t0])


def terminals(dims) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Each terminal as (end 1, end 2, outward unit normal)."""
    (l, w), _, _ = dims
    upper, lower = arms(dims)
    return {"upper": (*upper.corners(), upper.along),
            "lower": (*lower.corners(), lower.along),
            "wide": (np.array([l, -w/2]), np.array([l, w/2]), np.array([1., 0.]))}


def inside(dims, x, y, eps=1e-9) -> np.ndarray:
    """True for points in the device (boundary included)."""
    path = Path(outline(dims))
    pts = np.column_stack((np.ravel(x), np.ravel(y)))
    res = path.contains_points(pts, radius=eps) | path.contains_points(pts, radius=-eps)
    return res.reshape(np.broadcast(x, y).shape)


@dataclass(frozen=True)
class Star(Geometry):
    """
    The star geometry with dims ((l, w), (l1, w1, alpha), (l2, w2, beta)). Solutions are loaded with the shared
    loader (geometry.Geometry.load); the linear interpolation leaves NaNs only outside the convex hull of the
    mesh, i.e. a few grid points on the edge at most, which take the nearest value.
    """
    dims: tuple = STAR_DIMS
    mask_eps: ClassVar[float] = 1e-9
    default_nlines: ClassVar[int] = 9

    def extent(self):
        v = outline(self.dims)
        return (float(v[:, 0].min()), float(v[:, 1].min())), (float(v[:, 0].max()), float(v[:, 1].max()))

    def mask(self, x, y, eps=None):
        return ~inside(self.dims, x, y, self.mask_eps if eps is None else eps)

    def streamplot(self, ax, x, y, ux, uy, *, nlines=None, color="white", line_scale=1.0, smooth: bool|int=False,
                   arrow_xs=(-3.6, -1.4, 2.2), arrowlength=0.05, linewidth=0.6):
        """
        Streamlines from the least-squares stream function, nlines of them split between the arms by flux, with
        arrowheads where they cross the x values in arrow_xs. line_scale multiplies linewidth and arrowlength.
        No smoothing by default.
        """
        nlines = self.default_nlines if nlines is None else nlines
        ux, uy = smooth_flux(ux, uy, smooth)
        psi, fluxes = stream_function(x, y, ux, uy, self.dims)
        levels = streamline_levels(x, y, psi, fluxes["lower"], nlines)
        cs = ax.contour(x, y, psi, levels=levels, colors=color, linewidths=linewidth*line_scale, linestyles="solid")
        _add_arrows(ax, cs, x, y, ux, uy, arrow_xs, color, arrowlength*line_scale)
        return psi

    def format_axes(self, ax):
        format_star_axes(ax)

    def add_outline(self, ax, **kwargs):
        add_outline(ax, self.dims, **kwargs)

    def add_boundary_conditions(self, ax, bcs, **kwargs):
        """bcs = (Teq, dT, dV): the upper arm at Teq+dT and 0 mV, the lower arm at Teq and -dV, the wide channel at Teq-dT and +dV."""
        add_terminals(ax, self.dims, terminal_labels(bcs), **kwargs)


def as_star(geometry) -> Star:
    """A Star from a Star or a dims tuple."""
    return geometry if isinstance(geometry, Star) else Star(geometry)


def terminal_labels(bcs) -> dict[str, str]:
    Teq, dT, dV = bcs
    return {"upper": f"{Teq+dT:g} K\n0 mV", "lower": f"{Teq:g} K\n{-dV:g} mV", "wide": f"{Teq-dT:g} K\n{dV:g} mV"}


# ---data---
def section(sol: Solution, field: str, x0: float):
    """y and the x component of the heat (field="q") or charge ("j") flux along the vertical line x = x0."""
    ix = np.argmin(np.abs(sol.x[:, 0] - x0))
    comp = getattr(sol, field + "x")[ix]
    keep = ~np.ma.getmaskarray(comp)
    return np.asarray(sol.y[ix][keep]), np.asarray(comp[keep])


# ---stream function---
def stream_function(x, y, ux, uy, dims) -> tuple[np.ma.MaskedArray, dict[str, float]]:
    """
    Stream function psi of a divergence-free in-plane flux u (d psi/dy = ux, d psi/dx = -uy), on the regular grid.

    psi is found once for the whole device, so that all its parts share one psi, as the least-squares
    solution of the finite-difference relations between neighbouring grid points inside the device:
        psi[i, j+1] - psi[i, j] = dy * (ux[i, j] + ux[i, j+1]) / 2
        psi[i+1, j] - psi[i, j] = -dx * (uy[i, j] + uy[i+1, j]) / 2,
    with psi = 0 on the bottom wall at the wide terminal. Pairs whose midpoint lies outside the device are
    left out (near the tip the gap between the arms is narrower than a grid step).
    Integrating along paths instead (e.g. column by column) carries the error of any badly resolved
    point, such as the grid points next to the singular tip, into everything integrated after it, which
    shows up as kinks in the streamlines; here that error stays local.
    Also returns the fluxes through the lower arm, the upper arm and the wide channel, integrated
    independently along single columns: F_lower + F_upper should equal F_wide.
    """
    xs, ys = x[:, 0], y[0, :]
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    mask = np.ma.getmaskarray(ux)
    qx, qy = np.ma.filled(ux, 0.), np.ma.filled(uy, 0.)
    y_tip = tip(dims)[1]
    psi = np.zeros(x.shape)

    def runs(col):
        """Contiguous unmasked index ranges [i0, i1) of one column."""
        good = np.concatenate(([False], ~mask[col], [False])).astype(int)
        edges = np.flatnonzero(np.diff(good))
        return list(zip(edges[::2], edges[1::2]))

    def column_flux(x0, upper_half):
        col = np.argmin(np.abs(xs - x0))
        total = 0.
        for i0, i1 in runs(col):
            if upper_half is None or (ys[i0] > y_tip) == upper_half:
                total += scipy.integrate.trapezoid(qx[col, i0:i1], dx=dy) + (qx[col, i0] + qx[col, i1-1]) * dy / 2
        return total

    (l, _), (l1, _, a), (l2, _, b) = dims
    # half a grid step is added at each wall, as the first/last grid points lie inside the device
    fluxes = {"lower": column_flux(-0.5 * l2 * np.cos(b), False),
              "upper": column_flux(-0.5 * l1 * np.cos(a), True),
              "wide": column_flux(0.5 * l, None)}

    # unknowns: the grid points inside the device
    index = np.full(x.shape, -1)
    index[~mask] = np.arange(np.count_nonzero(~mask))
    rows, cols, vals, rhs = [], [], [], []

    def add_pairs(i_a, j_a, i_b, j_b, diff):
        """Equations psi[b] - psi[a] = diff for the pairs with both ends, and their midpoint, inside the device."""
        ok = (index[i_a, j_a] >= 0) & (index[i_b, j_b] >= 0)
        ok &= inside(dims, (xs[i_a] + xs[i_b]) / 2, (ys[j_a] + ys[j_b]) / 2)
        n0 = len(rhs)
        n = np.count_nonzero(ok)
        eq = np.arange(n0, n0 + n)
        rows.extend([eq, eq]); cols.extend([index[i_b, j_b][ok], index[i_a, j_a][ok]])
        vals.extend([np.ones(n), -np.ones(n)]); rhs.extend(diff[ok])

    I, J = np.meshgrid(np.arange(x.shape[0]), np.arange(x.shape[1]), indexing="ij")
    add_pairs(I[:, :-1], J[:, :-1], I[:, 1:], J[:, 1:], dy * (qx[:, :-1] + qx[:, 1:]) / 2)
    add_pairs(I[:-1], J[:-1], I[1:], J[1:], -dx * (qy[:-1] + qy[1:]) / 2)
    # gauge: psi = 0 on the bottom wall at the wide terminal, half a grid step below its lowest grid point
    last = np.flatnonzero((~mask).any(axis=1))[-1]
    j0 = np.flatnonzero(~mask[last])[0]
    rows.append([len(rhs)]); cols.append([index[last, j0]]); vals.append([1.]); rhs.append(qx[last, j0] * dy / 2)

    A = scipy.sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                shape=(len(rhs), index.max() + 1))
    solution = scipy.sparse.linalg.spsolve((A.T @ A).tocsc(), A.T @ np.array(rhs))
    psi[~mask] = solution  # type: ignore
    return np.ma.masked_array(psi, mask), fluxes


def streamline_levels(x, y, psi, lower_flux, nlines=9):
    """
    nlines psi levels, equally spaced in flux within each arm, the arms getting lines in proportion to their
    flux (at least one each). The dividing streamline between the two arms' flows starts at the tip, so a level
    at (or very near) its value would run into the tip; spacing the levels within each arm keeps them half a
    spacing away from it.
    """
    last = np.flatnonzero((~np.ma.getmaskarray(psi)).any(axis=1))[-1]
    column = psi[last].compressed()
    bottom, top = column[0], column[-1]
    # the dividing streamline carries psi = bottom + flux through the lower arm (it leaves the tip at an
    # angle, so psi sampled next to the tip is not a good estimate of it)
    divide = bottom + lower_flux
    n_lower = int(np.clip(round(nlines * (divide - bottom) / (top - bottom)), 1, nlines - 1))
    n_upper = nlines - n_lower
    lower = bottom + (divide - bottom) * (np.arange(n_lower) + 0.5) / n_lower
    upper = divide + (top - divide) * (np.arange(n_upper) + 0.5) / n_upper
    return np.sort(np.concatenate((lower, upper)))


# ---panels---
def flux_panel(ax: axes.Axes, sol: Solution, star, field: str, cmap, norm, nlines=9, line_color="white",
               arrow_xs=(-3.6, -1.4, 2.2), arrowlength=0.05):
    """|flux| as a colour map with streamlines and arrowheads; field is "q" or "j". See streamline_levels."""
    star = as_star(star)
    ux, uy = getattr(sol, field + "x"), getattr(sol, field + "y")
    mag = np.ma.sqrt(ux**2 + uy**2)
    ax.pcolormesh(sol.x, sol.y, mag, cmap=cmap, norm=norm, shading="nearest", rasterized=True, zorder=-2)
    psi = star.streamplot(ax, sol.x, sol.y, ux, uy, nlines=nlines, color=line_color, arrow_xs=arrow_xs,
                          arrowlength=arrowlength)
    ax.set_aspect("equal")
    return psi


def _add_arrows(ax, contours, x, y, ux, uy, arrow_xs, color, arrowlength):
    """An arrowhead on every streamline at each x in arrow_xs, pointing along the flux."""
    xs, ys = x[:, 0], y[0, :]
    pos, vec = [], []
    for path in contours.get_paths():
        # use the path's own vertices, split into its separate lines at each MOVETO; path.to_polygons()
        # would simplify the path (with no transform, its tolerance is in data units), leaving long chords
        # that cut across curved streamlines. Interpolate on the segment that crosses each x0.
        starts = np.flatnonzero(path.codes == Path.MOVETO)[1:] if path.codes is not None else []
        for verts in np.split(path.vertices, starts):
            for x0 in arrow_xs:
                d = verts[:, 0] - x0
                for i in np.flatnonzero(d[:-1] * d[1:] <= 0):
                    seg = verts[i+1] - verts[i]
                    if seg[0] == 0:
                        continue
                    p = verts[i] + seg * (x0 - verts[i, 0]) / seg[0]
                    ix, iy = np.argmin(np.abs(xs - p[0])), np.argmin(np.abs(ys - p[1]))
                    flow = np.array([np.ma.filled(ux[ix, iy], 0.), np.ma.filled(uy[ix, iy], 0.)])
                    pos.append(p)
                    vec.append(np.sign(np.dot(seg, flow)) * seg / np.linalg.norm(seg))
    if not pos:
        return
    pos, vec = np.array(pos), np.array(vec)
    ax.quiver(pos[:, 0], pos[:, 1], vec[:, 0], vec[:, 1], color=color, pivot="mid", zorder=3,
              scale=1/arrowlength, scale_units="inches", units="inches", width=arrowlength/8,
              headwidth=5, headlength=6, headaxislength=6, minlength=0, minshaft=0)


def add_terminals(ax: axes.Axes, dims, labels: dict[str, str], depth=1.5, fontsize=6):
    """Coloured boxes outside each terminal, labelled with its boundary conditions."""
    for name, (p1, p2, out) in terminals(dims).items():
        corners = [p1, p2, p2 + depth*out, p1 + depth*out]
        ax.add_patch(PolygonPatch(corners, closed=True, fc=TERMINAL_COLORS[name], ec="none", zorder=1))
        # label in the part of the box inside the axes (the arms' boxes are cut at x = -6)
        centre = (p1 + p2) / 2 + min(depth, 1.0) / 2 * out
        ax.text(centre[0], centre[1], labels[name], color="white", fontsize=fontsize, ha="center", va="center",
                zorder=4, linespacing=1.1)


def add_outline(ax: axes.Axes, dims, **kwargs):
    v = outline(dims)
    ax.plot(v[:, 0], v[:, 1], **({"color": "black", "lw": 0.3} | kwargs))


def format_star_axes(ax: axes.Axes, xlim=(-6, 4), ylim=(-3, 3), xlabel=True, ylabel=True):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.5))
    if xlabel:
        ax.set_xlabel("x [μm]")
    else:
        ax.xaxis.set_ticklabels([])
    if ylabel:
        ax.set_ylabel("y [μm]")
    else:
        ax.yaxis.set_ticklabels([])


def _nice_range(arrays, hi_pct=99.5):
    """(0, the hi_pct percentile of the values in arrays)."""
    vals = np.concatenate([np.ma.compressed(a) for a in arrays])
    return 0., np.percentile(vals, hi_pct)


# ---figure---
def figure_7(run_dir, bcs=(70, 5, 5), dims=STAR_DIMS, section_x=1.0, savepath="figure_7.pdf",
             q_range=None, j_range=None):
    """
    Fig. 7: |Q| (top) and |J| (bottom) with streamlines from the VTE and the DTE, and Q_x, -J_x along x = section_x.
    bcs = (Teq, dT, dV): the upper arm is at Teq+dT and 0 mV, the lower arm at Teq and -dV, the wide
    channel at Teq-dT and +dV (dT in K, dV in mV). The colour ranges default to 0 up to the
    99.5th percentile of both solutions.
    """
    _, dT, dV = bcs
    star = as_star(dims)
    vte = load_solution(solution_files(run_dir, "bifluid", dT, dV, 0, 0), star, flux_scale=MILLI)
    dte = load_solution(solution_files(run_dir, "diffusive", dT, dV), star, flux_scale=MILLI)

    with plt.style.context(STYLE), plt.rc_context({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7}):
        fig = plt.figure(figsize=(7.0, 3.25), layout="constrained")
        gs = fig.add_gridspec(2, 4, width_ratios=(10, 10, 0.45, 4.3), wspace=0.04, hspace=0.04)

        rows = (("q", "heat", "magma", q_range, "|Q| [mW/μm²]", r"$Q_x$ [mW/μm²]", 1),
                ("j", "charge", "viridis", j_range, "|J| [mA/μm²]", r"$-J_x$ [mA/μm²]", -1))
        letters = iter("abcdef")
        for r, (field, name, cmap, rng, cbar_title, prof_label, sign) in enumerate(rows):
            vmax: Any
            mags = [np.ma.sqrt(getattr(s, field + "x")**2 + getattr(s, field + "y")**2) for s in (vte, dte)]
            vmin, vmax = rng if rng is not None else _nice_range(mags)
            norm = Normalize(vmin, vmax)
            dev_axes = [fig.add_subplot(gs[r, c]) for c in (0, 1)]
            for c, (ax, sol, model) in enumerate(zip(dev_axes, (vte, dte), ("VTE", "DTE"))):
                flux_panel(ax, sol, star, field, cmap, norm)
                star.add_boundary_conditions(ax, bcs)
                ax.axvline(section_x, color=SECTION_COLOR, lw=1.2, ls="-" if model == "VTE" else "--", zorder=3)
                ax.text(0.97, 0.93, f"({next(letters)}) {model},\n{name} flux", transform=ax.transAxes,
                        ha="right", va="top", fontsize=7)
                format_star_axes(ax, xlabel=(r == 1), ylabel=(c == 0))

            cax = fig.add_subplot(gs[r, 2])
            simple_colorbar(cax, [plt.get_cmap(cmap)(v) for v in np.linspace(0, 1, 64)],
                            list(np.linspace(vmin, vmax, 64)), ticks=tuple(t for t in ticker.MaxNLocator(5).tick_values(vmin, vmax) if vmin <= t <= vmax),
                            formatter=lambda v: f"{v:g}")
            cax.tick_params(labelsize=7)
            cax.set_title(cbar_title, fontsize=7, pad=4)

            pax = fig.add_subplot(gs[r, 3])
            for sol, model, ls in ((vte, "VTE", "-"), (dte, "DTE", "--")):
                yy, comp = section(sol, field, section_x)
                pax.plot(yy, sign * comp, color=SECTION_COLOR, ls=ls, lw=1.5, label=f"{model} {name}")
            pax.set_xlim(-star.dims[0][1]/2, star.dims[0][1]/2)
            pax.set_ylim(0, 1.2 * pax.get_ylim()[1])
            pax.set_ylabel(prof_label)
            pax.legend(loc="lower center", fontsize=7)
            pax.text(0.93, 0.93, f"({next(letters)})", transform=pax.transAxes, ha="right", va="top", fontsize=8)
            if r == 1:
                pax.set_xlabel("y [μm]")
            else:
                pax.xaxis.set_ticklabels([])
        fig.savefig(savepath, dpi=600)
    return fig


def check(run_dir, dims=STAR_DIMS, bcs=(70, 5, 5)):
    """Print flux conservation (lower + upper = wide) and the terminal values of T and V for both solutions."""
    _, dT, dV = bcs
    star = as_star(dims)
    for kind, files in (("bifluid", solution_files(run_dir, "bifluid", dT, dV, 0, 0)),
                        ("diffusive", solution_files(run_dir, "diffusive", dT, dV))):
        sol = load_solution(files, star, flux_scale=MILLI)
        for field in ("q", "j"):
            _, f = stream_function(sol.x, sol.y, getattr(sol, field + "x"), getattr(sol, field + "y"), star.dims)
            print(f"{kind:9s} {field}: lower {f['lower']:.5g} + upper {f['upper']:.5g} = {f['lower'] + f['upper']:.5g}"
                  f" vs wide {f['wide']:.5g} (mW or mA per um of depth)")
        for name, (p1, p2, out) in terminals(star.dims).items():
            mid = (p1 + p2) / 2 - 0.02 * out
            ix, iy = np.argmin(np.abs(sol.x[:, 0] - mid[0])), np.argmin(np.abs(sol.y[0] - mid[1]))
            print(f"    {name:5s} terminal: T = {sol.T[ix, iy]:.4f} K, V = {sol.V[ix, iy]:.4f} mV")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fig. 7 (fluid-mixing geometry) from a star run directory")
    parser.add_argument("run_dir")
    parser.add_argument("--out", default="figure_7.pdf")
    parser.add_argument("--check", action="store_true", help="print flux conservation and terminal values")
    args = parser.parse_args()
    if args.check:
        check(args.run_dir)
    figure_7(args.run_dir, savepath=args.out)
