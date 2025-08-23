import csv
import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import axes, cm, colors, ticker, figure, patches, text  # , transforms
from matplotlib import font_manager
from matplotlib.contour import QuadContourSet
from matplotlib.patches import Rectangle
from typing import Any, Sequence

# from mpl_toolkits.axes_grid1 import Divider, make_axes_locatable
import streamlines
from colorbar import get_cvals, cmap_norm_levels, plot_colorbars
# import cmocean
# import palettable

temp_colors = ["midnightblue", "#1a61bf", "#006bcf", "#1ea5b4", "orange", "#e65727", "#ce1e41", "maroon"]
div_t, delta_t, prefactor_t = 25, 0.0075, 100/3
cmaps = mpl.colormaps
volt_cmap = cmaps["viridis"]
volt_colors = np.array([volt_cmap(x) for x in np.linspace(0, 1, 8)])
# volt_cvals = np.array([-6, -0.01, -5e-6, -5e-7, 5e-7, 5e-6, 0.01, 6])
v1, v2 = 5e-6, 5e-7
volt_cvals = np.array([-6, -0.01, -v1, -v2, v2, v1, 0.01, 6])
vorticity_colors = ["#ff00e6","#7d0aad","#010c5e","grey","#1d5e01","#52b528","#d6c400"]
lim = 0.01
vorticity_cvals = list(np.array([-1, -1/25, -1/100, 0.0, 1/100, 1/25, 1]) * lim)


def in_rect(xs: np.ndarray, ys: np.ndarray, p1: tuple[float, float], p2: tuple[float, float], eps=0.):
    return (p1[0]-eps <= xs) & (xs <= p2[0]+eps) & (p1[1]-eps <= ys) & (ys <= p2[1]+eps)


def in_circle(xs: np.ndarray, ys: np.ndarray, origin: tuple[float, float], R: float, eps=0.):
    x0, y0 = origin
    return (xs-x0)**2 + (ys-y0)**2 <= (R+eps)**2


def get_mask(dims, x, y, eps=0.):
    a, b, R, d = dims
    opening = np.sqrt(R**2 - (R-d)**2)
    return ~(
        in_rect(x, y, (-a, -b), (a, b), 0) | 
        in_circle(x, y, (a+R-d, 0), R, eps) | 
        in_rect(x, y, (a-d, -opening), (a-2*eps, opening))
    )


def save_mask(dims):
    x = np.linspace(-dims[0], dims[0]+2*dims[2]-dims[3], 1000)
    y = np.linspace(-dims[2], dims[2], 1000)
    xx, yy = np.meshgrid(x, y)
    mask = (get_mask(dims, xx, yy).astype(int) * 128) + 127
    ax = plt.gca()
    ax.imshow(mask, cmap="gray", norm=colors.Normalize(vmin=0, vmax=255))
    ax.set_aspect("equal")
    ax.axis("off")
    plt.savefig("mask.svg", dpi=500)


def get_dims(path=""):
    with open(path + "dims.csv", newline="") as file:
        reader = csv.reader(file, delimiter=",", quotechar='"')

        _ = reader.__next__()  # read header line
        dims = []
        for row in reader:
            dims += [float(row[0])]
    
    a, b, R, d, viscBound, scaleFactor = dims
    return a, b, R, d


def load_data(path, dims, indices: Any=slice(None), eps=-2e-3) -> np.ma.MaskedArray:
    data = np.moveaxis(np.load(path), -1, 0)
    nvar = data.shape[0] - 2
    x, y = data[:2]
    mask_2d = get_mask(dims, x, y, eps)
    mask_3d = np.concatenate((
        np.zeros((2,) + x.shape, dtype=bool),
        np.tile(mask_2d, reps=(nvar, 1, 1))
    ))
    masked_data = np.ma.masked_array(data, mask_3d)
    return masked_data[indices]


def name(dT, dV):
    return f"dT-{dT}K-dV-{dV}mV"


def print_statistics(var_name: str, delta: float, dims, data) -> dict[str, float]:
    out: dict[str, float] = {}

    x, y, z = data
    a = dims[0]

    if delta >= 0:
        print(f'Average {var_name} in the chamber:', np.average(z[x > a]))

        print(f'Maximum {var_name} above:', np.max(z[(x > a) & (y > 0)]))
        print(f'Minimum {var_name} below:', np.min(z[(x > a) & (y < 0)]))
        print(f'Reminder: if min {var_name} below < max {var_name} above, we have inversion!')
    else:
        print(f'Average {var_name} in the chamber:', np.average(z[x > a]))

        print(f'Maximum {var_name} below:', np.max(z[(x > a) & (y < 0)]))
        print(f'Minimum {var_name} above:', np.min(z[(x > a) & (y > 0)]))
        print(f'Reminder: if min {var_name} above < max {var_name} below, we have inversion!')

    out["average_chamber"] = np.average(z[x > a])
    out["average_up"] = np.average(z[(x > a) & (y > 0)])
    out["average_down"] = np.average(z[(x > a) & (y < 0)])
    out["std_up"] = np.std(z[(x > a) & (y > 0)], ddof=1) # type: ignore
    out["std_down"] = np.std(z[(x > a) & (y < 0)], ddof=1) # type: ignore

    # find points at which z has extrema
    # the distance between these points is the "order parameter" for inversion
    # z_up = z[(x > a) & (y > 0)]
    # z_down = z[(x > a) & (y < 0)]
    # xmin, ymin = x[z == np.min(z_down)], y[z == np.min(z_down)]
    # xmax, ymax = x[z == np.max(z_up)], y[z == np.max(z_up)]

    return out


def add_boundary_conditions(ax: axes.Axes, dims: tuple[float, ...], bcs: tuple[float, ...], clr: tuple[str, str] | str="black", bg: tuple[float, float]=(0, 1)):
    (a, b, R, _) = dims
    (Teq, dT, dV) = bcs
    contours = None

    if type(clr) is str:
        clr = (clr, clr)

    # find a filled QuadContourSet in ax
    for coll in ax.collections:
        if isinstance(coll, QuadContourSet) and len(coll.get_facecolor())> 0:
            contours = coll
    if contours is None:
        raise RuntimeError("add_boundary_conditions must be called after contourf!")
    top_bg, bottom_bg = contours.colorizer.to_rgba(np.array(bg), norm=False)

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


def calculate_divergence(x, y, qx, qy):
    div = np.ma.zeros_like(qx)
    dx, dy = x[1, 0] - x[0, 0], y[0, 1] - y[0, 0]
    
    for y_it in range(qx.shape[1]):
        for slc in np.ma.clump_unmasked(qx[:, y_it]):
            div[slc, y_it] += np.gradient(qx[slc, y_it], dx)
    
    for x_it in range(qy.shape[0]):
        for slc in np.ma.clump_unmasked(qy[x_it, :]):
            div[x_it, slc] += np.gradient(qy[x_it, slc], dy)

    return div


def plot_divergence(bcs, dims):
    _, dT, dV = bcs
    x, y, qx, qy = load_data(f"./graphiteResults/J-{name(dT, dV)}.npy", dims, indices=slice(4))
    div = calculate_divergence(x, y, qx, qy)
    
    fig, ax = plt.subplots(1, 1)
    stuff = cmap_norm_levels(vorticity_colors, vorticity_cvals)
    color_kwargs = {"cmap": stuff[0], "norm": stuff[1], "locator": stuff[2]}
    density_plot(ax, dims, (x, y, div), **color_kwargs)
    fig.savefig(f"div_{name(dT, dV)}.png")
 

def density_plot(plot_ax: axes.Axes, dims, data, cbar_ax: axes.Axes | None=None, **kwargs):
    for ax in (plot_ax, ):
        for axis in ax.xaxis, ax.yaxis:
            axis.set_minor_locator(ticker.AutoMinorLocator(2))

    x, y, z = data

    if "levels" not in kwargs.keys():
        kwargs["levels"] = 999

    contours = plot_ax.contourf(x + dims[0], y, z, zorder=-2, extend="both", **kwargs)
    plot_ax.set_rasterization_zorder(-1)
    plot_ax.set_aspect('equal')

    if cbar_ax is not None:
        if "cmap" in kwargs.keys() and "norm" in kwargs.keys():
            plt.colorbar(cm.ScalarMappable(kwargs["norm"], kwargs["cmap"]), cax=cbar_ax)
        else:
            plt.colorbar(contours, cax=cbar_ax)
        cbar_ax.yaxis.set_ticks_position("left")

    plot_ax.set_xlabel("x [μm]")
    plot_ax.set_ylabel("y [μm]")


def plot_temp(ax, dims, bcs, data, cbar_ax=None, draft=False, **kwargs):
    a = dims[0]
    Teq, dT, dV = bcs   
    x, _, T = data

    if dT == 0:
        dT = 0.025 * dV # magic numbers

    avT = np.average(T[x > a])
    temp_cmap, temp_norm, levels = cmap_norm_levels(temp_colors, get_cvals(Teq, dT, div_t, avT, delta_t, prefactor_t), draft)
    density_plot(ax, dims, data, cmap=temp_cmap, norm=temp_norm, cbar_ax=cbar_ax, levels=levels, **kwargs)


def plot_veff(ax, dims, bcs, data, cbar_ax=None):
    _, _, dV = bcs
    x, _, V = data

    veff_cmap, veff_norm, levels = cmap_norm_levels(volt_colors, volt_cvals)
    density_plot(ax, dims, data, cmap=veff_cmap, norm=veff_norm, cbar_ax=cbar_ax, levels=levels)
    

def plot_velocity(ax, dims, data, u_max, cbar_ax=None):
    norm = colors.Normalize(vmin=0, vmax=u_max, clip=False)
    cmap = cmaps["viridis"]
    density_plot(ax, dims, data, cmap=cmap, norm=norm, cbar_ax=cbar_ax)


def tunnel_fig_template() -> tuple[figure.Figure, tuple[axes.Axes, axes.Axes]]:
    return plt.subplots(1, 2, width_ratios=[1, 10], figsize=(10, 6), gridspec_kw={"wspace": 0.05})


def plot_all(dims, bcs):
    (Teq, dT, dV) = bcs
    
    # load the dataset
    vte_all = load_data("Results/" + name(dT, dV) + ".npy", dims)

    x, y = vte_all[(0, 1),]

    print("Plotting temperature...")
    temp_fig, (cbar_ax, plot_ax) = tunnel_fig_template()
    plot_temp(plot_ax, dims, bcs, vte_all[(0, 1, 2),], cbar_ax)
    temp_fig.savefig("temperature.png")

    print("Plotting effective potential...")
    veff_fig, (cbar_ax, plot_ax) = tunnel_fig_template()
    plot_veff(plot_ax, dims, bcs, vte_all[(0, 1, 2),], cbar_ax)
    veff_fig.savefig("effective_potential.png")

    ue = np.linalg.norm(vte_all[(4, 5),], axis=0)
    vte_ue = x, y, ue
    up = np.linalg.norm(vte_all[(6, 7),], axis=0)
    vte_up = x, y, up
    print("Max ue: ", np.max(ue))
    print("Max up: ", np.max(up))

    print("Plotting ue...")
    ue_fig, (plot_ax, cbar_ax) = tunnel_fig_template()
    plot_velocity(plot_ax, dims, vte_ue, np.max(ue), cbar_ax)
    ue_fig.savefig("ue.png")
    print("Plotting up...")
    up_fig, (plot_ax, cbar_ax) = tunnel_fig_template()
    plot_velocity(plot_ax, dims, vte_up, np.max(up)/10, cbar_ax)
    up_fig.savefig("up.png")


def inversion_plot(ax: axes.Axes, dims, dVs, datas):
    (a, b, R, d) = dims
    inversion = np.empty_like(dVs, dtype=float)
    std = np.empty_like(dVs, dtype=float)

    for it, dV in enumerate(dVs):
        x, y, T = datas[it]
        T_up = T[(x > a) & (y > 0)]
        T_down = T[(x > a) & (y < 0)]

        inversion[it] = (np.max(T_up) - np.min(T_down)) - (np.max(T_down) - np.min(T_up))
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


def add_bar(ax: axes.Axes, dims: tuple[float,...]):
    ax.set_clip_on(False)
    a, b, R, d = dims
    x, y, length = 2*(a+R)-d-0.2, a-R, 2
    ax.hlines(y, x-length, x, linewidth=2, color="k")
    ax.annotate(f"{length} μm", (x, y-0.3), ha="right", va="top")  # , size="x-small")


def voltage_control_figure(path, dims, Teq, dT, fig_dVs, inv_dVs, draft=False, frame=True):
    # assert len(fig_dVs) == 3
    nrows, ncols = 2, len(fig_dVs) + 2
    dV_cols = tuple(range(1, 1+len(fig_dVs)))
    heat_row, charge_row = 0, 1
    width_tot = 16.5

    # ---create figure---
    w_cbar, w_main, w_inv = 1, 10, 3
    h1, h2 = 10, 1
    fig = plt.figure(figsize=(width_tot, 5.2*(h1+h2)/h1), layout="compressed")
    
    w_ratios = (w_cbar,) + (0.25*w_main,) * 4 + (w_inv,)
    gridspec = fig.add_gridspec(nrows, ncols, width_ratios=w_ratios, hspace=0.1, wspace=0.1, bottom=0.5)
    axs_device: np.ndarray[tuple[int, int], np.dtype[np.object_]] = np.empty((2, len(fig_dVs)), dtype=np.object_)

    # ---device plots---
    for col_it, (dV, col) in enumerate(zip(fig_dVs, dV_cols)):
        print(dV)
        
        x, y, T, V = load_data(f"{path}{name(dT, dV)}.npy", dims, indices=slice(4))
        V *= 1000  # change unit from V to mV
        avT = np.average(T[x > dims[0]])
        avV = np.average(V[x > dims[0]])
        temp_cvals = get_cvals(Teq, dT, div_t, avT, delta_t*dT/12.5, prefactor_t)
        temp_stuff = cmap_norm_levels(temp_colors, temp_cvals, draft)
        volt_cvals_copy = np.copy(volt_cvals)
        volt_cvals_copy[2:-2] += avV
        volt_stuff = cmap_norm_levels(volt_colors, volt_cvals_copy, draft)
        # heat_flux = load_data(f"{path}Q-{name(dT, dV)}.npy", dims, indices=slice(4))
        heat_flux: Any = load_data(f"{path}Q-{name(dT, dV)}.npy", dims, indices=slice(4))
        charge_flux: Any = load_data(f"{path}J-{name(dT, dV)}.npy", dims, indices=slice(4))

        for row, scalar_field, flux, stuff in ((heat_row, T, heat_flux, temp_stuff), (charge_row, V, charge_flux, volt_stuff)):
            axs_device[row, col_it] = fig.add_subplot(gridspec[row, col])
            density_plot(axs_device[row, col_it], dims, (x, y, scalar_field), cmap=stuff[0], norm=stuff[1], locator=stuff[2])
            streamlines.solenoidal_streamplot(axs_device[row, col_it], flux, dims, ntunnel=2, smooth=1)
            # add_boundary_conditions(axs[row][col], dims, (Teq, dT, dV))

    for row in (heat_row, charge_row):
        for col in range(len(fig_dVs)):
            axs_device[row, col].annotate(f"{chr(ord("a") + col + row*len(fig_dVs))})", xy=(1, 1), xycoords="axes fraction", ha="right", va="top")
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
                add_bar(axs_device[row, col], dims)

    # ---inversion axes---
    ax_inversion = fig.add_subplot(gridspec[:, -1])
    datas = [load_data(f"{path}{name(dT, dV)}.npy", dims, indices=slice(3)) for dV in inv_dVs]
    inversion_plot(ax_inversion, dims, inv_dVs, datas)
    # ext = inversion_ax.get_window_extent().extents
    # bot = axs[1][0].get_window_extent().min[1]
    # new_ext = fig_inv.transSubfigure.inverted().transform(((ext[0], bot), (ext[2], ext[3])))
    # print(new_ext)
    # new_bbox = transforms.Bbox(new_ext)
    # inversion_ax.set_position(new_bbox)

    # ---colorbar axes---
    temp_cvals = get_cvals(Teq, dT, div_t, Teq, delta_t*dT, prefactor_t)
    ax_cbar_temp = fig.add_subplot(gridspec[heat_row, 0])
    plot_colorbars(ax_cbar_temp, 2, temp_colors, temp_cvals)
    ax_cbar_volt = fig.add_subplot(gridspec[charge_row, 0])
    plot_colorbars(ax_cbar_volt, 3, volt_colors, volt_cvals)

    # dV increases annotation
    fig_title = fig
    fig_title.suptitle(r"$\Delta V$ increases", va="top", x=0.5, y=0.1, fontsize="medium")
    # fig_title.suptitle("Temperature\nPotential", va="top", x=0.5, y=0.7, fontsize="medium")
    left, right = (0.3, 0.15), (0.7, 0.15)
    fig_title.add_artist(patches.FancyArrowPatch(
        left, right, arrowstyle="-|>, head_width=0.15", 
        mutation_scale=20, color="k", capstyle="butt", joinstyle="miter"
    ))

    fig.savefig("inversion.svg", dpi=1000)
    return fig


def vte_vs_dte(path, dims, bcs, draft=False):
    heat_row, charge_row = 0, 1

    # ---create figure---
    nrows, ncols = 2, 3
    w_cbar, w_main = 1, 10
    cols_device = 1, 2
    fig: figure.Figure
    axs: Sequence[Sequence[axes.Axes]]
    # fig = plt.figure(figsize=(w_cbar + w_main, 5.6))
    # gridspec = fig.add_gridspec(2, 4)
    # axs = np.empty((2, 2))
    fig, axs = plt.subplots(nrows, ncols, figsize=(7, 5.6), gridspec_kw={"hspace": 0.05, "wspace": 0.05}, width_ratios=(w_cbar, w_main, w_main), layout="constrained")

    # ---device plots---
    Teq, dT, dV = bcs
    volt_cvals = np.linspace(-0.02, 0.02, 8)

    vte_data = np.ma.concatenate((
        load_data(f"{path}{name(dT, dV)}.npy", dims, indices=slice(4)),
        load_data(f"{path}Q-{name(dT, dV)}.npy", dims, indices=slice(2, 4)),
        load_data(f"{path}J-{name(dT, dV)}.npy", dims, indices=slice(2, 4))
    ))
    dte_data = np.ma.concatenate((
        load_data(f"{path}diff-{name(dT, dV)}.npy", dims, indices=slice(4)),
        load_data(f"{path}Qdiff-{name(dT, dV)}.npy", dims, indices=slice(2, 4)),
        load_data(f"{path}Jdiff-{name(dT, dV)}.npy", dims, indices=slice(2, 4))
    ))

    for col, data in zip(cols_device, (vte_data, dte_data)):
        x, y, T, V, qx, qy, jx, jy = data
        V *= 1000  # change unit from V to mV
        print(np.max(np.abs(V)))

        avT = np.average(T[x > dims[0]])
        # avV = np.average(V[x > dims[0]])
        # volt_cvals_copy = np.copy(volt_cvals)
        # volt_cvals_copy[2:-2] += avV
        temp_stuff = cmap_norm_levels(temp_colors, get_cvals(Teq, dT, div_t, avT, delta_t, prefactor_t), draft)
        volt_stuff = cmap_norm_levels(volt_colors, volt_cvals, draft)
        # for x, y, z, ux, uy, stuff, row
        # temperature plot
        density_plot(axs[heat_row][col],   dims, (x, y, T), cmap=temp_stuff[0], norm=temp_stuff[1], locator=temp_stuff[2])
        streamlines.solenoidal_streamplot(
            axs[heat_row][col],   (x, y, qx, qy), dims, draft=draft, smooth=False
        )
        # voltage plot
        density_plot(axs[charge_row][col], dims, (x, y, V), cmap=volt_stuff[0], norm=volt_stuff[1], locator=volt_stuff[2])
        streamlines.solenoidal_streamplot(
            axs[charge_row][col], (x, y, jx, jy), dims, draft=draft, smooth=False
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

    # add_boundary_conditions(axs[0][0], dims, bcs)
    for row in range(nrows):
        for col in cols_device:
            # add_boundary_conditions(axs[row][col], dims, bcs)
            axs[row][col].xaxis.set_major_locator(ticker.MultipleLocator(4))
            axs[row][col].yaxis.set_major_locator(ticker.MultipleLocator(4))
            axs[row][col].xaxis.set_minor_locator(ticker.MultipleLocator(1))
            axs[row][col].yaxis.set_minor_locator(ticker.MultipleLocator(1))

    temp_cvals = get_cvals(Teq, dT, div_t, Teq, delta_t, prefactor_t)
    plot_colorbars(axs[0][0], 2, temp_colors, temp_cvals)
    plot_colorbars(axs[1][0], 2, volt_colors, volt_cvals)
    
    fig.savefig("vte_vs_dte.svg", dpi=200)
    # return fig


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
    # x, y, T, V = load_data(f"{path}diff-{name(dT, dV)}.npy", _dims, indices=slice(4))
    data = load_data(f"{path}J-{name(dT, 0)}.npy", _dims, indices=slice(4))
    x, y, jT = data[0], data[1], data[2:4]
    jV = load_data(f"{path}J-{name(0, dV)}.npy", _dims, indices=slice(2, 4))
    jT_flux = np.sum(jT[1, :, 500][x[:, 0] < a])
    jV_flux = np.sum(jV[1, :, 500][x[:, 0] < a])
    dV = - jT_flux/jV_flux
    j = jT + dV * jV
    print(dV)
    # temp_stuff = cmap_norm_levels(temp_colors, Teq, dT, 2.5, avT, 1e-4, 10, draft=draft)
    # density_plot(ax, dims, (x, y, T), cmap=temp_stuff[0], norm=temp_stuff[1], locator=temp_stuff[2])
    streamlines.solenoidal_streamplot(ax, (x, y, j[0], j[1]), dims, draft=draft)
    mask = (~get_mask(dims, x, y)).astype(float)
    ax.contourf(x+a, y, mask, alpha=0.3, cmap="gray")
    fig.savefig("no_net_charge_current.svg")


def single_panel(path, dims, bcs, draft=False):
    a = dims[0]
    Teq, dT, dV = bcs
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    x, y, T = load_data(f"{path}{name(dT, dV)}.npy", _dims, indices=slice(3))
    heat_flux = load_data(f"{path}Q-{name(dT, dV)}.npy", _dims, indices=slice(4))
    avT = np.average(T[x > a])
    temp_stuff = cmap_norm_levels(temp_colors, get_cvals(Teq, dT, div_t, avT, delta_t, prefactor_t), draft=draft)
    density_plot(ax, dims, (x, y, T), cmap=temp_stuff[0], norm=temp_stuff[1], locator=temp_stuff[2])
    streamlines.solenoidal_streamplot(ax, heat_flux, dims, draft=draft)  # type:ignore
    print("inv", np.max(T[(x>a) & (y>0)]) - np.min(T[(x>a) & (y<0)]))
    fig.savefig("single_panel.svg")


def main(path, dims, bcs):
    _, dT, dV = bcs

    x, y, T = load_data(f"{path}{name(dT, dV)}.npy", dims, indices=((0, 1, 2),))

    temp_fig, (cbar_ax, plot_ax) = tunnel_fig_template()
    plot_temp(plot_ax, dims, bcs, (x, y, T), cbar_ax)

    q_data: Any = load_data(f"{path}Q-{name(dT,dV)}.npy", dims, indices=((0, 1, 10, 11),))
    streamlines.solenoidal_streamplot(plot_ax, q_data, dims)
    temp_fig.savefig("temperature.pdf")


if __name__ == "__main__":
    plt.style.use("michele.mplstyle")
    font_manager.fontManager.addfont("Helvetica.ttf")
    _dims = (0.5, 1.25, 6, 0.01)
    _bcs = (70, 12.5, 0)
    _path = "graphiteResults/"
    # _path = 
    # _bcs = (70, 0, 1)
    # debug_integration(_path, _dims, _bcs)
    # main(_path, _dims, _bcs)
    voltage_control_figure(_path, _dims, 70, 0.025, (-6, -2.5, 0, 6), (-6, -3, 0, 3, 6), draft=False, frame=False)
    # plot_divergence(_bcs, _dims)
    # vte_vs_dte(_path, _dims, _bcs, draft=False)
    # single_panel(_path, _dims, _bcs, draft=False)
    # fig, ax = plt.subplots(1, 1, figsize=(3, 4))
    # dT = 0.025
    # inv_dVs = (-6, -3, 0, 3, 6)
    # datas = [load_data(f"{_path}{name(dT, dV)}.npy", _dims, indices=slice(3)) for dV in inv_dVs]
    # inversion_plot(ax, _dims, inv_dVs, datas)
    # fig.savefig("inversion_only.svg", dpi=300)
