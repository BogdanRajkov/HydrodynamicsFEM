import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import axes, ticker, figure, text
from matplotlib import font_manager
from matplotlib.patches import Rectangle, PathPatch, Arc
from matplotlib.path import Path
from typing import Any, Sequence

# from mpl_toolkits.axes_grid1 import Divider, make_axes_locatable
from postprocessing import \
    load_data, name, name_w_velocities, calculate_divergence, density_plot, get_mask, add_bar, setup_sketch, c_red
import streamlines
from colorbar import get_cvals, cmap_norm_levels, nested_colorbars
# import cmocean
# import palettable

temp_colors = ["midnightblue", "#1a61bf", "#006bcf", "#1ea5b4", "orange", "#e65727", "#ce1e41", "maroon"]
div_t, delta_t, prefactor_t = 25, 0.0075, 100/3
cmaps = mpl.colormaps
volt_cmap = cmaps["viridis"]
volt_colors = [volt_cmap(x) for x in np.linspace(0, 1, 11)]
# volt_colors[4] = "gray"
# volt_cvals = np.array([-6, -0.01, -5e-6, -5e-7, 5e-7, 5e-6, 0.01, 6])
# v1, v2 = 1e-4, 4e-5
v1, v2 = 1e-3, 5e-4
volt_cvals = np.array([-1, -0.02, -0.005, -v1, -v2, 0, v2, v1, 0.005, 0.02, 1])
# v1, v2 = 1e-2, 5e-3
# volt_cvals = np.array([-1, -0.2, -0.05, -v1, -v2, 0, v2, v1, 0.05, 0.2, 1])
vorticity_colors = ["#ff00e6","#7d0aad","#010c5e","grey","#1d5e01","#52b528","#d6c400"]
lim = 0.01
vorticity_cvals = list(np.array([-1, -1/25, -1/100, 0.0, 1/100, 1/25, 1]) * lim)
ms_colors = ["#1518d4", "#1eb4fa", "#50b39c", "#d2f200"]


def add_boundary_conditions(ax: axes.Axes, dims: tuple[float, ...], bcs: tuple[float, ...], clr: tuple[str, str] | str="black", bg: tuple[float, float]=(0, 1)):
    (a, b, R, _) = dims
    (Teq, dT, dV) = bcs
    # contours = None

    if type(clr) is str:
        clr = (clr, clr)

    # find a filled QuadContourSet in ax
    # for coll in ax.collections:
    #     if isinstance(coll, QuadContourSet) and len(coll.get_facecolor())> 0:
    #         contours = coll
    # if contours is None:
    #     raise RuntimeError("add_boundary_conditions must be called after contourf!")
    # top_bg, bottom_bg = contours.colorizer.to_rgba(np.array(bg), norm=False)

    ref_rect = Rectangle((-a, b), 2*a, a)
    ax.add_artist(ref_rect)

    ct = "{0} K\n{1} mV"
    cb = "{1} mV\n{0} K"
    # t = "{0}K"
    # v = "{1}mV"
    # text = "{1} mV"
    # xpos, ypos = dims[0], b + 0.2
    xpos, ypos = 0, R-0.5
    kwargs: dict[str, Any] = {"fontweight": "bold", "ha": "left"}  # , "size": "x-small"}
    top_kwargs: dict[str, Any] = {"va": "top", "c": clr[0]}  # , "backgroundcolor": top_bg}
    bot_kwargs: dict[str, Any] = {"va": "bottom", "c": clr[1]}  # , "backgroundcolor": bottom_bg}
    texts: list[text.Text] = []
    texts += [ax.text(xpos,  ypos,  ct.format(Teq-dT, -dV), **(kwargs | top_kwargs))]
    texts += [ax.text(xpos, -ypos,  cb.format(Teq+dT, +dV), **(kwargs | bot_kwargs))]
    # texts += [ax.text(xpos,  ypos + 1,  t.format(Teq-dT, -dV), **(kwargs | top_kwargs))]
    # texts += [ax.text(xpos, -ypos,      t.format(Teq+dT, +dV), **(kwargs | bot_kwargs))]
    # texts += [ax.text(xpos,  ypos,      v.format(Teq-dT, -dV), **(kwargs | top_kwargs))]
    # texts += [ax.text(xpos, -ypos - 1,  v.format(Teq+dT, +dV), **(kwargs | bot_kwargs))]
    # fig = ax.get_figure(root=True)
    # assert fig is not None
    # fig.draw_without_rendering()
    # desired_width = ref_rect.get_window_extent().width
    ref_rect.remove()
    # for txt in texts:
    #     scale = desired_width / txt.get_window_extent().width
    #     txt.set_fontsize(txt.get_fontproperties().get_size_in_points() * scale * 0.8)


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


def plot_geometry_outline(ax: axes.Axes, dims: tuple[float, ...], inset: float | None = None,
                           lw_outer: float = 1.5, lw_inner: float = 0.75, label_offset: float | None = None):
    """
    Draw the tunnel-chamber outline (dims = (a, b, R, d)) onto ax: the true
    union boundary in black, a thin inset copy in red, and red arcs (clipped
    to the geometry's interior) centred on the two points O, O' where the
    circle and rectangle boundaries meet. Everything is drawn with Path,
    PathPatch and Arc patches rather than ax.plot, so no two differently-
    shaped segments (straight vs curved) ever share a line join.
    """
    a, b, R, d = dims
    opening = np.sqrt(R**2 - (R-d)**2)
    if inset is None:
        inset = d/2
    if label_offset is None:
        label_offset = 0.04 * R

    line_offset = (lw_inner + lw_outer)/72

    def add_outline(a_, b_, R_, d_, t_, color, lw):
        verts, (arc_c, arc_d, th1, th2) = _tunnel_chamber_outline(a_, b_, R_, d_, t_)
        ax.add_patch(PathPatch(Path(verts), fill=False, edgecolor=color, lw=lw, zorder=2))
        ax.add_patch(Arc(arc_c, arc_d, arc_d, theta1=th1, theta2=th2, color=color, lw=lw, zorder=2))

    add_outline(a, b, R, d, 0., "black", lw_outer)
    add_outline(a, b, R, d, line_offset, c_red, lw_inner)

    O, Op = (2*a, opening), (2*a, -opening)
    for (cx, cy), label, va in ((O, "O", "bottom"), (Op, "O'", "top")):
        for th1, th2 in _interior_arcs(cx, cy, opening, a, b, R, d):
            ax.add_patch(
                Arc((cx, cy), 2*opening, 2*opening, theta1=th1, theta2=th2,
                color=c_red, lw=lw_inner, zorder=1)
            )
        ax.plot(cx, cy, "o", color="black", ms=1, zorder=3)
        ax.annotate(label, (cx, cy), (cx + label_offset, cy + label_offset * np.sign(cy)),
                    color="black", ha="left", va=va, zorder=3)

    ax.set_aspect("equal")


def plot_divergence(bcs, dims):
    _, dT, dV = bcs
    x, y, qx, qy = load_data(f"./graphite/strongElDoped/results/J-{name(dT, dV)}.npy", dims, indices=slice(4))
    div = calculate_divergence(x, y, qx, qy)
    
    fig, ax = plt.subplots(1, 1)
    color_kwargs = cmap_norm_levels(vorticity_colors, vorticity_cvals)
    density_plot(ax, dims, (x, y, div), **color_kwargs)
    fig.savefig(f"div_{name(dT, dV)}.png")


def inversion_plot(ax: axes.Axes, dims, dVs, datas):
    (a, b, R, d) = dims
    inversion = np.empty_like(dVs, dtype=float)
    std = np.empty_like(dVs, dtype=float)

    for it, dV in enumerate(dVs):
        x, y, T = datas[it]
        T_up = T[(x > a) & (y > 0)]
        T_down = T[(x > a) & (y < 0)]

        inversion[it] = (np.max(T_up) - np.min(T_down)) 
        # inversion[it] = (np.max(T_up) - np.min(T_down)) - (np.max(T_down) - np.min(T_up))
        # inversion[it] = np.average(T_up) - np.average(T_down)
        std[it] = np.sqrt(np.std(T_up)**2 + np.std(T_down)**2)  # type:ignore
        # xmin, ymin = x[T == np.min(T_down)], y[T == np.min(T_down)]
        # xmax, ymax = x[T == np.max(T_up)], y[T == np.max(T_up)]
        # dmax = np.sqrt((xmax-R-a+d)**2 + ymax**2)
        # dmin = np.sqrt((xmin-R-a+d)**2 + ymin**2)
        # print(f"{dV=}, {np.average(T[x > a])=}\n{np.max(T_up)=}, (x, y)=({xmax}, {ymax}), {dmax=}\n{np.min(T_down)=}, (x, y)=({xmin}, {ymin}), {dmin=}\n")
    inversion *= 1000
    std *= 1000

    cblue = "#29AECB"
    cred = "#ce1e41"
    # print(dVs, inversion, std)
    xs = np.linspace(min(dVs), max(dVs))
    top_line = CubicSpline(dVs, inversion+std)(xs)
    mid_line = CubicSpline(dVs, inversion)(xs)
    bot_line = CubicSpline(dVs, inversion-std)(xs)

    ax.scatter(dVs, inversion, color=cblue)
    ax.fill_between(xs, top_line, bot_line, alpha=0.3, color=cblue, zorder=2) # type: ignore
    ax.plot(xs, mid_line, color=cblue)
    ax.set_xlim(left=-6, right=6)
    # ax.set_ylim(bottom=-4, top=6)
    # ax.set_yticks([-2, 0, 2, 4])
    # ax.set_ylim(bottom=0)
    ax.set_xlabel("$\\Delta$V [mV]")
    ax.set_ylabel("T inversion [mK]")
    # ax.annotate("phonon-only\nhydrodynamics", (2.5, 1.85), color=cred, size="x-small")
    ax.annotate("ph only", (2.6, 1.4), color=cred)

    ax.xaxis.set_major_locator(ticker.MultipleLocator(3))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(1))
    
    ax.hlines(1.8, -10, 10, colors=cred, linestyles="dashed", linewidth=1) # type: ignore


def voltage_control_figure(path, dims, Teq, dT, fig_dVs, inv_dVs, draft=False, frame=True):
    # assert len(fig_dVs) == 3
    nrows, ncols = 2, len(fig_dVs) + 2
    dV_cols = tuple(range(1, 1+len(fig_dVs)))
    heat_row, charge_row = 0, 1
    # width_tot = 16.5
    width_tot = 12

    # ---create figure---
    w_cbar, w_main, w_inv = 1, 10, 3
    h1, h2 = 10, 1
    fig = plt.figure(figsize=(width_tot, 5.2*(h1+h2)/h1), layout="compressed")
    
    w_ratios = (w_cbar,) + (0.25*w_main,) * len(fig_dVs) + (w_inv,)
    # w_ratios = (w_cbar,) + (0.25*w_main,) * len(fig_dVs)
    gridspec = fig.add_gridspec(nrows, ncols, width_ratios=w_ratios, hspace=0.1, wspace=0.1)
    axs_device: np.ndarray[tuple[int, int], np.dtype[np.object_]] = np.empty((2, len(fig_dVs)), dtype=np.object_)

    # ---device plots---
    for col_it, (dV, col) in enumerate(zip(fig_dVs, dV_cols)):
        print(dV)
        
        x, y, T, V = load_data(f"{path}{name(dT, dV)}.npy", dims, indices=slice(4))
        T1, V1 = load_data(f"{path}{name(dT, 0)}.npy", dims, indices=((2, 3),))
        V *= 1000  # change unit from V to mV
        V1 *= 1000  # change unit from V to mV
        avT = np.average(T[x > dims[0]])
        avV = np.average(V[x > dims[0]])
        T += (T1 - 70)
        V += V1
        temp_cvals = get_cvals(Teq, dT, div_t, avT, delta_t*dT/12.5, prefactor_t)
        temp_stuff = cmap_norm_levels(temp_colors, temp_cvals, draft=draft)
        volt_cvals_copy = np.copy(volt_cvals)
        volt_cvals_copy[2:-2] += avV
        nclrs = 300000000 if dV == 0 else None
        volt_stuff = cmap_norm_levels(volt_colors, volt_cvals_copy, draft=draft, nclrs=nclrs)
        heat_flux: Any = load_data(f"{path}Q-{name(dT, dV)}.npy", dims, indices=slice(4))
        charge_flux: Any = load_data(f"{path}J-{name(dT, dV)}.npy", dims, indices=slice(4))
        heat1: Any = load_data(f"{path}Q-{name(dT, 0)}.npy", dims, indices=slice(4))
        charge1: Any = load_data(f"{path}J-{name(dT, 0)}.npy", dims, indices=slice(4))
        heat_flux[2:4] += heat1[2:4]
        charge_flux[2:4] += charge1[2:4]

        for row, scalar_field, flux, stuff in ((heat_row, T, heat_flux, temp_stuff), (charge_row, V, charge_flux, volt_stuff)):
            clr = "black" if row == 0 else "white"
            ext = "both" if row == 0 else "neither"
            axs_device[row, col_it] = fig.add_subplot(gridspec[row, col])
            density_plot(axs_device[row, col_it], dims, (x, y, scalar_field), **stuff, extend=ext)
            streamlines.solenoidal_streamplot(axs_device[row, col_it], flux, dims, smooth=False, line_scale=1.5, color=clr)
            if row == 0:
                add_boundary_conditions(axs_device[row][col_it], dims, (Teq, dT, dV))

    for row in (heat_row, charge_row):
        for col in range(len(fig_dVs)):
            # axs_device[row, col].annotate(f"{chr(ord("a") + col + row*len(fig_dVs))})", xy=(1, 1), xycoords="axes fraction", ha="right", va="top")
            # place axis labels on the bottom left axis
            if row == nrows-1:    
                axs_device[row, col].set_xlabel("x [μm]")
            else:  # remove ticklabels from all other axes
                axs_device[row, col].xaxis.set_ticklabels([])
                axs_device[row, col].set_xlabel("")
            if col == min(dV_cols):    
                axs_device[row, col].set_ylabel("y [μm]")
            else:  # remove ticklabels from all other axes
                axs_device[row, col].yaxis.set_ticklabels([])
                axs_device[row, col].set_ylabel("")
            # set axis ticks
            for axis in (axs_device[row, col].xaxis, axs_device[row, col].yaxis):
                axis.set_major_locator(ticker.MultipleLocator(4))
                axis.set_minor_locator(ticker.MultipleLocator(2))

            # overwrites everything above            
            if not frame:
                axs_device[row, col].axis("off")
                if col == len(fig_dVs) - 1:
                    add_bar(axs_device[row, col], dims)

    # ---inversion axes---
    ax_inversion = fig.add_subplot(gridspec[:, -1])
    datas = [load_data(f"{path}{name(dT, dV)}.npy", dims, indices=slice(3)) for dV in inv_dVs]
    inversion_plot(ax_inversion, dims, inv_dVs, datas)

    # ---colorbar axes---
    temp_cvals = get_cvals(Teq, dT, div_t, Teq, delta_t*dT/12.5, prefactor_t)
    ax_cbar_temp = fig.add_subplot(gridspec[heat_row, 0])
    ax_cbar_temp.axis("off")
    ax_cbar_temp1 = ax_cbar_temp.inset_axes((3/8, 0, 5/8, 1))
    cbar_kwargs: dict[str, Any] = {}
    # cbar_kwargs["rel_widths"] = (1, 1)
    cbar_kwargs["title"] = "Temperature (K)"
    cbar_kwargs["label_formatter"] = lambda x: f"{x}"
    cbar_kwargs["indices"] = ((0, 8), (1, 7))
    temp_cvals = get_cvals(Teq, dT, div_t, Teq, delta_t*dT/12.5, prefactor_t)
    nested_colorbars(ax_cbar_temp1, 2, temp_colors, temp_cvals, **cbar_kwargs)
    ax_cbar_volt = fig.add_subplot(gridspec[charge_row, 0])
    cbar_kwargs = {}
    # cbar_kwargs["rel_widths"] = (1, 1)
    cbar_kwargs["title"] = "Voltage (mV)"
    cbar_kwargs["label_formatter"] = lambda x: f"{x}" if np.abs(x) > 1e-3 else f"{x:.0e}"
    cbar_kwargs["indices"] = ((0, 11), (1, 10), (3, 8))
    nested_colorbars(ax_cbar_volt, 3, volt_colors, volt_cvals, **cbar_kwargs)

    # dV increases annotation
    # fig_title = fig
    # fig_title.suptitle(r"$\Delta V$ increases", va="top", x=0.5, y=0.1, fontsize="medium")
    # fig_title.suptitle("Temperature\nPotential", va="top", x=0.5, y=0.7, fontsize="medium")
    # left, right = (0.3, 0.15), (0.7, 0.15)
    # fig_title.add_artist(patches.FancyArrowPatch(
    #     left, right, arrowstyle="-|>, head_width=0.15", 
    #     mutation_scale=20, color="k", capstyle="butt", joinstyle="miter"
    # ))

    fig.savefig("inversion.svg", dpi=1000)
    return fig


def vte_vs_dte(path, dims, bcs, draft=False):
    heat_row, charge_row = 0, 1

    # ---create figure---
    nrows, ncols = 2, 3
    w_cbar, w_main = 1, 7
    cols_device = 1, 2
    fig: figure.Figure
    axs: Sequence[Sequence[axes.Axes]]
    # fig = plt.figure(figsize=(w_cbar + w_main, 5.6))
    # gridspec = fig.add_gridspec(2, 4)
    # axs = np.empty((2, 2))
    fig, axs = plt.subplots(nrows, ncols, figsize=(7, 5.6), gridspec_kw={"hspace": 0.05, "wspace": 0.05}, width_ratios=(w_cbar, w_main, w_main), layout="constrained")

    # ---device plots---
    Teq, dT, dV = bcs
    # volt_cvals = list(np.linspace(-0.02, 0.02, 9)) 
    # volt_colors = [volt_cmap(x) for x in np.linspace(0, 1, 5)]
    # volt_cvals_copy = [-6, -1e-3, 0, 1e-3, 6]
    # stuff = cmap_norm_levels(volt_colors, volt_cvals_copy)
    # added_level = 0.04
    # volt_colors = [volt_colors[0], stuff["cmap"](stuff["norm"](-added_level))] + volt_colors[1:-1] + [stuff["cmap"](stuff["norm"](added_level)), volt_colors[-1]]
    # volt_cvals_copy = [-6, -added_level, -1e-3, 0, 1e-3, added_level, 6]

    ue, up = 0, 0
    vte_data = np.ma.concatenate((
        load_data(f"{path}{name(dT, dV)}-Ue0-{ue}-Up0-{up}.npy", dims, indices=slice(4)),
        load_data(f"{path}Q-{name(dT, dV)}-Ue0-{ue}-Up0-{up}.npy", dims, indices=slice(2, 4)),
        load_data(f"{path}J-{name(dT, dV)}-Ue0-{ue}-Up0-{up}.npy", dims, indices=slice(2, 4))
    ))
    # vte_path="/home/br414/FEMdata/graphiteZeroVelTerminals/"
    # vte_data = np.ma.concatenate((
    #     load_data(f"{vte_path}{name(dT, dV)}/solutions-sparse-linear.npy", dims, indices=slice(4)),
    #     load_data(f"{vte_path}{name(dT, dV)}/Q-sparse-linear.npy", dims, indices=slice(2, 4)),
    #     load_data(f"{vte_path}{name(dT, dV)}/J-sparse-linear.npy", dims, indices=slice(2, 4))
    # ))
    dte_data = np.ma.concatenate((
        load_data(f"{path}diff-{name(dT, dV)}.npy", dims, indices=slice(4)),
        load_data(f"{path}Qdiff-{name(dT, dV)}.npy", dims, indices=slice(2, 4)),
        load_data(f"{path}Jdiff-{name(dT, dV)}.npy", dims, indices=slice(2, 4))
    ))

    for col, data in zip(cols_device, (vte_data, dte_data)):
        x, y, T, V, qx, qy, jx, jy = data
        V *= 1000  # change unit from V to mV

        print("Heat flux:")
        print(np.sum(qy[:100, 500]))
        print("Charge flux:")
        print(np.sum(jy[:100, 500]))

        avT = np.average(T[x > dims[0]])
        # avV = np.average(V[x > dims[0]])
        # volt_cvals_copy = np.copy(volt_cvals)
        # volt_cvals_copy[2:-2] += avV
        avV = np.average(V[x > dims[0]])
        volt_cvals_copy = np.copy(volt_cvals)
        volt_cvals_copy[2:-2] += avV
        print(col)
        print(np.min(V[y > 0]))
        temp_stuff = cmap_norm_levels(temp_colors, get_cvals(Teq, dT, div_t, avT, delta_t, prefactor_t), draft=draft)
        volt_stuff = cmap_norm_levels(volt_colors, volt_cvals_copy, draft=draft)
        # for x, y, z, ux, uy, stuff, row
        # temperature plot
        density_plot(axs[heat_row][col],   dims, (x, y, T), extend="both", **temp_stuff)
        streamlines.solenoidal_streamplot(
            axs[heat_row][col],   (x, y, qx, qy), dims, smooth=False, color="black", line_scale=1.5,
        )
        # voltage plot
        density_plot(axs[charge_row][col], dims, (x, y, V), extend="both", **volt_stuff)
        streamlines.solenoidal_streamplot(
            axs[charge_row][col], (x, y, jx, jy), dims, smooth=False, line_scale=1.5, color="white"
        )

    for row in range(nrows):
        for col in cols_device:
            # place axis and tick labels on "outer" axes only
            if row == nrows-1:    
                axs[row][col].set_xlabel("x [μm]")
            else:
                axs[row][col].xaxis.set_ticklabels([])
                axs[row][col].set_xlabel("")
            if col == 0:    
                axs[row][col].set_ylabel("y [μm]")
            else:
                axs[row][col].yaxis.set_ticklabels([])
                axs[row][col].set_ylabel("")
            
            axs[row][col].axis("off")
            add_bar(axs[row][col], dims)

    add_boundary_conditions(axs[0][1], dims, bcs)
    for row in range(nrows):
        for col in cols_device:
            # add_boundary_conditions(axs[row][col], dims, bcs)
            axs[row][col].xaxis.set_major_locator(ticker.MultipleLocator(4))
            axs[row][col].yaxis.set_major_locator(ticker.MultipleLocator(4))
            axs[row][col].xaxis.set_minor_locator(ticker.MultipleLocator(1))
            axs[row][col].yaxis.set_minor_locator(ticker.MultipleLocator(1))

    cbar_kwargs: dict[str, Any] = {}
    # cbar_kwargs["rel_widths"] = (1, 1)
    cbar_kwargs["title"] = "Temperature (K)"
    cbar_kwargs["label_formatter"] = lambda x: f"{x}"
    cbar_kwargs["indices"] = ((0, 8), (1, 7))
    temp_cvals = get_cvals(Teq, dT, div_t, Teq, delta_t, prefactor_t)
    nested_colorbars(axs[0][0], 2, temp_colors, temp_cvals, **cbar_kwargs)
    cbar_kwargs = {}
    # cbar_kwargs["rel_widths"] = (1, 1)
    cbar_kwargs["title"] = "Voltage (mV)"
    cbar_kwargs["label_formatter"] = lambda x: f"{x}"
    cbar_kwargs["indices"] = ((0, 11), (1, 10))
    nested_colorbars(axs[1][0], 2, volt_colors, volt_cvals, **cbar_kwargs)

    axs[0][1].set_title("VTE")
    axs[0][2].set_title("DTE")

    fig.savefig("vte_vs_dte.svg", dpi=1000)
    # return fig


def vte_vs_dte_new(paths, dims, bcs, draft=False, lines=None, save=True, savepath="figure.png"):
    """
    paths --- list of list, each top-level list contains paths to the three solution files
    """
    heat_row, charge_row = 0, 1

    # ---create figure---
    nrows, ncols = 2, len(paths) + 1
    w_cbar, w_main = 1, 7
    cols_device = range(1, 1+len(paths))
    fig: figure.Figure
    axs: Sequence[Sequence[axes.Axes]]
    # fig = plt.figure(figsize=(w_cbar + w_main, 5.6))
    # gridspec = fig.add_gridspec(2, 4)
    # axs = np.empty((2, 2))
    fig, axs = plt.subplots(nrows, ncols, figsize=(3*ncols-2, 5.6), gridspec_kw={"hspace": 0.05, "wspace": 0.05}, width_ratios=(w_cbar,) + (w_main,)*len(paths), layout="constrained")

    # ---device plots---
    Teq, dT, dV = bcs
    # volt_cvals = list(np.linspace(-0.02, 0.02, 9)) 
    # volt_colors = [volt_cmap(x) for x in np.linspace(0, 1, 5)]
    # volt_cvals_copy = [-6, -1e-3, 0, 1e-3, 6]
    # stuff = cmap_norm_levels(volt_colors, volt_cvals_copy)
    # added_level = 0.04
    # volt_colors = [volt_colors[0], stuff["cmap"](stuff["norm"](-added_level))] + volt_colors[1:-1] + [stuff["cmap"](stuff["norm"](added_level)), volt_colors[-1]]
    # volt_cvals_copy = [-6, -added_level, -1e-3, 0, 1e-3, added_level, 6]

    data = []
    for path in paths:
        data += [
            np.ma.concatenate((
                load_data(path[0], dims, indices=slice(4)),
                load_data(path[1], dims, indices=slice(2, 4)),
                load_data(path[2], dims, indices=slice(2, 4))
            ))
        ]

    if lines is None:
        lines = ((2, 3), ) * len(cols_device)
    for col, datum, line in zip(cols_device, data, lines):
        x, y, T, V, qx, qy, jx, jy = datum
        V *= 1000  # change unit from V to mV

        # mark extrema positions
        # if col == 1:
        #     Vmax = np.max(V[(x > 0.5) & (y < 0)])
        #     axs[charge_row][1].scatter(x[V == Vmax][0] + 0.5, y[V == Vmax][0], marker="+", color="k")
        #     Vmin = np.min(V[(x > 0.5) & (y > 0)])
        #     axs[charge_row][1].scatter(x[V == Vmin][0] + 0.5, y[V == Vmin][0], marker="+", color="k")

        # print("Heat flux:")
        # # "integrate" the flux over the tunnel below and above the chamber
        # print(np.sum(qy[:100, 500]))
        # print(np.sum(qy[:100, 700]))
        # print()

        avT = np.average(T[x > dims[0]])
        # avV = np.average(V[x > dims[0]])
        # volt_cvals_copy = np.copy(volt_cvals)
        # volt_cvals_copy[2:-2] += avV
        avV = np.average(V[x > dims[0]])
        volt_cvals_copy = np.copy(volt_cvals)
        volt_cvals_copy[2:-2] += avV
        # print("voltage gradient flips at:")
        # print(np.min(np.where(V[:,599]>0)))
        # print(np.min(np.where(V[:,600]<0)))
        # print("-"*10)
        # print(col)
        # print(np.min(V[y > 0]))
        temp_stuff = cmap_norm_levels(temp_colors, get_cvals(Teq, max(dT, 0.1), div_t, avT, delta_t, prefactor_t), draft=draft)
        volt_stuff = cmap_norm_levels(volt_colors, volt_cvals_copy, draft=draft)
        # for x, y, z, ux, uy, stuff, row
        # temperature plot
        density_plot(axs[heat_row][col],   dims, (x, y, T), extend="both", **temp_stuff)
        streamlines.solenoidal_streamplot(
            axs[heat_row][col],   (x, y, qx, qy), dims, smooth=False, color="black", line_scale=1.5, nlines=line
        )
        # voltage plot
        density_plot(axs[charge_row][col], dims, (x, y, V), extend="both", **volt_stuff)
        streamlines.solenoidal_streamplot(
            axs[charge_row][col], (x, y, jx, jy), dims, smooth=False, line_scale=1.5, color="white", nlines=line
        )
        # panel_label = chr(ord('a') + col - min(cols_device))
        # axs[0][col].annotate(f"$\\mathbf{{{panel_label}}})$", xy=(12, 5.5), fontweight="bold", ha="left", va="top")
        # axs[0][col].annotate(f"${{{panel_label}}})$", xy=(12, 5.5), fontweight="bold", ha="left", va="top")
        # panel_label = chr(ord('a') + len(cols_device) + col - min(cols_device))
        # axs[1][col].annotate(f"$\\mathbf{{{panel_label}}})$", xy=(12, 5.5), fontweight="bold", ha="left", va="top")
        # axs[1][col].annotate(f"${{{panel_label}}})$", xy=(12, 5.5), fontweight="bold", ha="left", va="top")

    for row in range(nrows):
        for col in cols_device:
            # place axis and tick labels on "outer" axes only
            if row == nrows-1:    
                axs[row][col].set_xlabel("x [μm]")
            else:
                axs[row][col].xaxis.set_ticklabels([])
                axs[row][col].set_xlabel("")
            if col == 0:    
                axs[row][col].set_ylabel("y [μm]")
            else:
                axs[row][col].yaxis.set_ticklabels([])
                axs[row][col].set_ylabel("")
            
            axs[row][col].axis("off")

    add_bar(axs[0][1], dims)
    # add_bar(axs[1][-1], dims)
    # add_boundary_conditions(axs[0][1], dims, bcs)
    for row in range(nrows):
        for col in cols_device:
            # add_boundary_conditions(axs[row][col], dims, bcs)
            axs[row][col].xaxis.set_major_locator(ticker.MultipleLocator(4))
            axs[row][col].yaxis.set_major_locator(ticker.MultipleLocator(4))
            axs[row][col].xaxis.set_minor_locator(ticker.MultipleLocator(1))
            axs[row][col].yaxis.set_minor_locator(ticker.MultipleLocator(1))

    cbar_kwargs: dict[str, Any] = {}
    # cbar_kwargs["rel_widths"] = (1, 1)
    cbar_kwargs["title"] = "Temperature (K)"
    cbar_kwargs["label_formatter"] = lambda x: f"{x}"
    cbar_kwargs["indices"] = ((0, 8), (1, 7))
    temp_cvals = get_cvals(Teq, max(dT, 0.1), div_t, Teq, delta_t, prefactor_t)
    nested_colorbars(axs[0][0], 2, temp_colors, temp_cvals, **cbar_kwargs)
    cbar_kwargs = {}
    # cbar_kwargs["rel_widths"] = (1, 1)
    cbar_kwargs["title"] = "Voltage (mV)"
    cbar_kwargs["label_formatter"] = lambda x: f"{x}"
    cbar_kwargs["indices"] = ((0, 11), (1, 10))
    nested_colorbars(axs[1][0], 2, volt_colors, volt_cvals, **cbar_kwargs)

    # axs[0][1].set_title("$\\mathbf{a})$ DTE, e$^-$ doped", size="medium")
    # axs[0][2].set_title("$\\mathbf{b})$ DTE, h$^+$ doped", size="medium")
    # axs[1][1].set_title("$\\mathbf{c})$ DTE, e$^-$ doped", size="medium")
    # axs[1][2].set_title("$\\mathbf{d})$ DTE, h$^+$ doped", size="medium")

    if save:
        fig.savefig(savepath, dpi=1000)
    return fig, axs


def vte_only(path, dims, bcs, draft=False):
    heat_row, charge_row = 0, 1

    # ---create figure---
    nrows, ncols = 2, 2
    w_cbar, w_main = 1, 10
    cols_device = 1, 
    fig: figure.Figure
    axs: Sequence[Sequence[axes.Axes]]
    fig, axs = plt.subplots(nrows, ncols, figsize=(3.5, 5), gridspec_kw={"hspace": 0.05}, width_ratios=(w_cbar, w_main), layout="constrained")

    # ---device plots---
    Teq, dT, dV = bcs
    volt_colors = [volt_cmap(x) for x in np.linspace(0, 1, 5)]
    volt_cvals_copy = [-0.06, -1e-3, 0, 1e-3, 0.06]
    stuff = cmap_norm_levels(volt_colors, volt_cvals_copy)
    volt_colors = [volt_colors[0], stuff["cmap"](stuff["norm"](-0.02))] + volt_colors[1:-1] + [stuff["cmap"](stuff["norm"](0.02)), volt_colors[-1]]
    volt_cvals_copy = [-0.06, -0.02, -1e-3, 0, 1e-3, 0.02, 0.06]

    # for a VTE calculation
    ue, up = 0, 0
    vte_data = np.ma.concatenate((
        load_data(f"{path}{name(dT, dV)}-Ue0-{ue}-Up0-{up}.npy", dims, indices=slice(4)),
        load_data(f"{path}Q-{name(dT, dV)}-Ue0-{ue}-Up0-{up}.npy", dims, indices=slice(2, 4)),
        load_data(f"{path}J-{name(dT, dV)}-Ue0-{ue}-Up0-{up}.npy", dims, indices=slice(2, 4))
    ))

    # for a diffusive calculation 
    # vte_data = np.ma.concatenate((
    #     load_data(f"{path}diff-{name(dT, dV)}.npy", dims, indices=slice(4)),
    #     load_data(f"{path}Qdiff-{name(dT, dV)}.npy", dims, indices=slice(2, 4)),
    #     load_data(f"{path}Jdiff-{name(dT, dV)}.npy", dims, indices=slice(2, 4))
    # ))

    for col, data in zip(cols_device, (vte_data,)):
        x, y, T, V, qx, qy, jx, jy = data
        V *= 1000  # change unit from V to mV

        print(f"{np.min(V)=}")
        print(f"heat   flux below: {np.trapezoid(qy[:, 500][x[:, 0] < dims[0]], dx=1e-2)}")
        print(f"charge flux below: {np.trapezoid(jy[:, 500][x[:, 0] < dims[0]], dx=1e-2)}")
        print(f"heat   flux above: {np.trapezoid(qy[:, 700][x[:, 0] < dims[0]], dx=1e-2)}")
        print(f"charge flux above: {np.trapezoid(jy[:, 700][x[:, 0] < dims[0]], dx=1e-2)}")

        # fig_section, ax_section = plt.subplots(1, 1)
        # ax_section.plot(y[50], V[50])
        # ax_section.set_xlabel("y [mum]")
        # ax_section.set_ylabel("V [mV]")
        # fig_section.savefig("test.png")

        avT = np.average(T[x > dims[0]])
        # if dT == 0 and dV == 0:
        #     dT, dV = 0.3, 1e-4
        temp_stuff = cmap_norm_levels(temp_colors, get_cvals(Teq, dT, div_t, avT, delta_t, prefactor_t), draft=draft)
        volt_stuff = cmap_norm_levels(volt_colors, volt_cvals_copy, draft=draft)
        # temperature plot
        density_plot(axs[heat_row][col],   dims, (x, y, T), extend="both", **temp_stuff)
        streamlines.solenoidal_streamplot(
            axs[heat_row][col],   (x, y, qx, qy), dims, smooth=False, color="black", line_scale=1.5,
        )
        # voltage plot
        density_plot(axs[charge_row][col], dims, (x, y, V), extend="both", **volt_stuff)
        streamlines.solenoidal_streamplot(
            axs[charge_row][col], (x, y, jx, jy), dims, smooth=False, line_scale=1.5, color="white"
        )

    for row in range(nrows):
        for col in cols_device:
            # place axis and tick labels on "outer" axes only
            if row == nrows-1:    
                axs[row][col].set_xlabel("x [μm]")
            else:
                axs[row][col].xaxis.set_ticklabels([])
                axs[row][col].set_xlabel("")
            if col == 0:    
                axs[row][col].set_ylabel("y [μm]")
            else:
                axs[row][col].yaxis.set_ticklabels([])
                axs[row][col].set_ylabel("")
            
            axs[row][col].axis("off")
            add_bar(axs[row][col], dims)

    add_boundary_conditions(axs[0][1], dims, bcs)
    for row in range(nrows):
        for col in cols_device:
            # add_boundary_conditions(axs[row][col], dims, bcs)
            axs[row][col].xaxis.set_major_locator(ticker.MultipleLocator(4))
            axs[row][col].yaxis.set_major_locator(ticker.MultipleLocator(4))
            axs[row][col].xaxis.set_minor_locator(ticker.MultipleLocator(1))
            axs[row][col].yaxis.set_minor_locator(ticker.MultipleLocator(1))

    cbar_kwargs: dict[str, Any] = {}
    cbar_kwargs["title"] = "Temperature (K)"
    cbar_kwargs["label_formatter"] = lambda x: f"{x}"
    cbar_kwargs["indices"] = ((0, 8), (1, 7))
    temp_cvals = get_cvals(Teq, dT, div_t, Teq, delta_t, prefactor_t)
    nested_colorbars(axs[0][0], 2, temp_colors, temp_cvals, **cbar_kwargs)
    cbar_kwargs = {}
    cbar_kwargs["title"] = "Voltage (mV)"
    cbar_kwargs["label_formatter"] = lambda x: f"{x}"
    cbar_kwargs["indices"] = ((0, 7), (1, 6))
    nested_colorbars(axs[1][0], 2, volt_colors, volt_cvals_copy, **cbar_kwargs)

    fig.savefig("vte_only.png", dpi=500)


def heat_flux_profile_vs_voltage(path, dims, dT, dVs):
    fig, ax = plt.subplots(1, 1)
    
    for dV in dVs:
        x, qy = load_data(path + "Q-" + name(dT, dV) + ".npy", dims, indices=((0, 11),))
        ax.plot(x[200:, 600], qy[200:, 600], label=f"{dV} mV")

    ax.legend()
    ax.hlines(0, 0, 15, color="k", zorder=0)
    ax.set_xlim(2, 12.5)
    ax.set_ylim(top=1e-6)
    fig.savefig("q.png")


def no_net_charge_current(path, dims, bcs, draft=False):
    a = dims[0]
    Teq, dT, dV = bcs
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    # x, y, T, V = load_data(f"{path}diff-{name(dT, dV)}.npy", dims, indices=slice(4))
    data = load_data(f"{path}J-{name(dT, 0)}-Ue0-0-Up0-0.npy", dims, indices=slice(4))
    x, y, jT = data[0], data[1], data[2:4]
    jV = load_data(f"{path}J-{name(0, dV)}-Ue0-0-Up0-0.npy", dims, indices=slice(2, 4))
    jT_flux = np.sum(jT[1, :, 500][x[:, 0] < a])
    jV_flux = np.sum(jV[1, :, 500][x[:, 0] < a])
    dV = - jT_flux/jV_flux
    j = jT + dV * jV
    print(dV)
    # temp_stuff = cmap_norm_levels(temp_colors, Teq, dT, 2.5, avT, 1e-4, 10, draft=draft)
    # density_plot(ax, dims, (x, y, T), cmap=temp_stuff[0], norm=temp_stuff[1], locator=temp_stuff[2])
    streamlines.solenoidal_streamplot(ax, (x, y, j[0], j[1]), dims)
    mask = (~get_mask(dims, x, y)).astype(float)
    ax.contourf(x+a, y, mask, alpha=0.3, cmap="gray")
    fig.savefig("no_net_charge_current.png")


def single_panel(path, dims, bcs, draft=False):
    a = dims[0]
    Teq, dT, dV = bcs
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    x, y, T = load_data(f"{path}{name(dT, dV)}.npy", dims, indices=slice(3))
    heat_flux = load_data(f"{path}Q-{name(dT, dV)}.npy", dims, indices=slice(4))
    avT = np.average(T[x > a])
    temp_stuff = cmap_norm_levels(temp_colors, get_cvals(Teq, dT, div_t, avT, delta_t, prefactor_t), draft=draft)
    density_plot(ax, dims, (x, y, T), **temp_stuff)
    streamlines.solenoidal_streamplot(ax, heat_flux, dims, draft=draft)  # type:ignore
    print("inv", np.max(T[(x>a) & (y>0)]) - np.min(T[(x>a) & (y<0)]))
    fig.savefig("single_panel.svg")


def figure_4(dims, bcs, draft=False):
    Teq, dT, dV = bcs
    ue, up = 0, 0
    dirs = ["graphite/strongElDoped/results", "graphite/weakHoleDoped/results", "graphite/strongElDoped/results"]
    # dirs = ["graphite/strongElDoped/results"]
    suffix = f"dT-{dT}K-dV-{dV}mV-Ue0-{ue}-Up0-{up}.npy"
    diff_suffix = f"dT-{dT}K-dV-{dV}mV.npy"
    paths = [
        [f"{dirs[0]}/{suffix}", f"{dirs[0]}/Q-{suffix}", f"{dirs[0]}/J-{suffix}"],
        [f"{dirs[1]}/{suffix}", f"{dirs[1]}/Q-{suffix}", f"{dirs[1]}/J-{suffix}"],
        [f"{dirs[2]}/diff-{diff_suffix}", f"{dirs[2]}/Qdiff-{diff_suffix}", f"{dirs[2]}/Jdiff-{diff_suffix}"],
    ]
    
    vte_vs_dte_new(paths, dims, bcs, draft=draft)


def dte_figure(dims, bcs, draft=False):
    _, dT, dV = bcs
    dirs = ["graphite/strongElDoped/results", "graphite/weakHoleDoped/results"]
    diff_suffix = f"dT-{dT}K-dV-{dV}mV.npy"
    paths = [
        [f"{dirs[0]}/diff-{diff_suffix}", f"{dirs[0]}/Qdiff-{diff_suffix}", f"{dirs[0]}/Jdiff-{diff_suffix}"],
        [f"{dirs[1]}/diff-{diff_suffix}", f"{dirs[1]}/Qdiff-{diff_suffix}", f"{dirs[1]}/Jdiff-{diff_suffix}"],
    ]
    
    vte_vs_dte_new(paths, dims, bcs, draft=draft, lines=((2, 3), (1, 2)))


def test_mean_value_property(dims, bcs):
    c_red, c_yellow = np.array([
        [206,  30,  65],
        [255, 213,  79]
    ])/255

    _, dT, dV = bcs
    dirs = ["graphite/strongElDoped/results", "graphite/strongElDoped/results"]
    suffix = f"dT-{dT}K-dV-{dV}mV-Ue0-0-Up0-0.npy"
    diff_suffix = f"dT-{dT}K-dV-{dV}mV.npy"
    calcs = [
        [f"{dirs[0]}/{suffix}", f"{dirs[0]}/Q-{suffix}", f"{dirs[0]}/J-{suffix}", "VTE"],
        [f"{dirs[0]}/diff-{diff_suffix}", f"{dirs[0]}/Qdiff-{diff_suffix}", f"{dirs[0]}/Jdiff-{diff_suffix}", "DTE"],
    ]

    fig, ax = plt.subplots()
    
    xc, yc = 200, 700
    x, y = np.empty(1), np.empty(1)  # dummy value
    # rs = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    rs = np.linspace(0, 0.8)
    for (paths, c) in zip(calcs, ("#D5474D", "#FFAC27")):
    # for (paths, c) in zip(calcs, (c_red, c_yellow)):
        print(paths[0])
        x, y, V = load_data(paths[0], dims, indices=((0, 1, 3),))
        x += dims[0]
        V *= 1e6
        print(x[xc, yc], y[xc, yc])
        Vc = V[xc, yc]
        print(np.max(V))
        print(Vc)
        Vav = np.empty_like(rs)
        for it, r in enumerate(rs):
            Vav[it] = np.average(V[(x-x[xc,yc])**2 + (y-y[xc,yc])**2 <= r**2])
        ax.plot(rs, Vav-Vav[0], label=paths[-1], color=c)
        print(Vav[-1] - Vav[0])

    setup_ax = ax.inset_axes((0.05, 0.45, 0.45, 0.45))
    setup_sketch(setup_ax, dims, probe_dims=(x[xc,yc], y[xc,yc], 0.7))

    ax.set_xlim(0, 0.8)
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlabel("probe radius $r_p$ [$\\rm \\mu m$]")
    ax.set_ylabel("$\\langle V_{\\rm eff}\\rangle_{\\rm probe} - V_{\\rm eff}(x_p, y_p)\\ [\\rm \\mu V]$")
    # ax.set_ylabel("$\\delta V\\ [\\rm \\mu V]$")
    # ax.set_title("Deviation from mean-value property")
    ax.legend(loc=(0.85, 0.13))
    ax.annotate(f"Probe center: $(x_p, y_p) = ({x[xc,yc]:.1f}\\ \\mathrm{{\\mu m}}, {y[xc,yc]:.1f}\\ \\mathrm{{\\mu m}})$", (0.31, 0.05))
    fig.savefig("mean_value.pdf", dpi=600)


def single_fluid_vs_bifluid(dims: tuple[float, ...], bcs: tuple[float, ...]):
    _, dT, dV = bcs
    VHE = [[f"graphiteVHE/results/{x}dT-{dT}K-U-0.npy" for x in ("", "Q-", "J-")]]
    single_fluid = [f"{{0}}/results/{x}mixed-{name(dT, dV)}-U0-0.npy" for x in ("", "Q-", "J-")]
    bifluid = [f"{{0}}/results/{x}{name_w_velocities(dT, dV, 0, 0)}.npy" for x in ("", "Q-", "J-")]
    el_doped = [[s.format("graphite/weakElDoped") for s in arr] for arr in [single_fluid, bifluid]]
    hl_doped = [[s.format("graphite/weakHoleDoped") for s in arr] for arr in [single_fluid, bifluid]]
    paths = [el_doped[0], hl_doped[0], el_doped[1], hl_doped[1]] + VHE
    fig, axs = vte_vs_dte_new(paths, dims, bcs, save=False)
    # fig, axs = vte_vs_dte_new(VHE, dims, bcs, save=False)
    
    # add titles to plots
    # axs[0][1].set_title("$\\mathbf{a})$ bifluid, e$^-$ doped", size="medium")
    # axs[0][2].set_title("$\\mathbf{b})$ single fluid, e$^-$ doped", size="medium")
    axs[0][1].set_title("$\\mathbf{a})$ single fluid VTE, e$^-$ doped", size="medium")
    axs[0][2].set_title("$\\mathbf{b})$ single fluid VTE, h$^+$ doped", size="medium")
    axs[0][3].set_title("$\\mathbf{c})$ bifluid VTE, e$^-$ doped", size="medium")
    axs[0][4].set_title("$\\mathbf{d})$ bifluid VTE, h$^+$ doped", size="medium")
    axs[0][5].set_title("$\\mathbf{e})$ VHE, undoped", size="medium")
    
    for ax in axs[0][1:]:
        add_boundary_conditions(ax, dims, bcs)
    
    for ax in axs[1]:
        ax.remove()
    
    fig.savefig("single-fluid-v3.png", dpi=400)


if __name__ == "__main__":
    plt.style.use("michele.mplstyle")
    font_manager.fontManager.addfont("Helvetica.ttf")
    _dims = (0.5, 1.25, 6, 0.01)
    _bcs = (70, 0.1, -1)
    _dT, _dV = 0.1, 0
    _path = "graphite/strongElDoped/results/"
    # debug_integration(_path, dims, _bcs)
    # main(_path, dims, _bcs)
    # vte_vs_dte("graphite/strongElDoped/results/", _dims, _bcs)
    # figure_4(_dims, _bcs, draft=False)
    # test_mean_value_property(_dims, _bcs)
    # dte_figure(_dims, _bcs)
    vte_only(_path, _dims, _bcs)
    # voltage_control_figure(_path, dims, 70, 0.1, (-6, 0, 6), (-6, -3, 0, 3, 6), draft=False, frame=False)
    # no_net_charge_current('graphite/strongElDoped/results/', dims, _bcs)
    # single_fluid_vs_bifluid(_dims, _bcs)
