import csv
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import axes, cm, colors, ticker, figure
from matplotlib import font_manager
from typing import Any

from scipy.interpolate import NearestNDInterpolator
from scipy.signal import savgol_filter

import streamlines

cmaps = mpl.colormaps

def in_rect(xs, ys, p1, p2, eps=0.):
    return (p1[0]-eps <= xs) & (xs <= p2[0]+eps) & (p1[1]-eps <= ys) & (ys <= p2[1]+eps)


def in_circle(xs, ys, origin, R, eps=0.):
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


def get_dims(path=""):
    with open(path + "dims.csv", newline="") as file:
        reader = csv.reader(file, delimiter=",", quotechar='"')

        _ = reader.__next__()  # read header line
        dims = []
        for row in reader:
            dims += [float(row[0])]
    
    a, b, R, d, viscBound, scaleFactor = dims
    return a, b, R, d


def load_data(path, dims, indices: Any=slice(None), eps=-2e-3):
    data = np.moveaxis(np.load(path), -1, 0)
    nvar = data.shape[0] - 2
    x, y = data[:2]
    mask_2d = get_mask(dims, x, y, eps)
    print("mask:", np.count_nonzero(mask_2d))
    mask_3d = np.concatenate((
        np.zeros((2,) + x.shape, dtype=bool),
        np.tile(mask_2d, reps=(nvar, 1, 1))
    ))
    masked_data = np.ma.masked_array(data, mask_3d)
    return masked_data[indices]


def norm(min, max):
    def _forward(x):
        return np.arctan(x)+np.pi/2

    def _inverse(x):
        return np.tan(x-np.pi/2)

    return colors.FuncNorm((_forward, _inverse), vmin=min,vmax=max) # type: ignore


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


def density_plot(plot_ax: axes.Axes, dims, data, cbar_ax=None, **kwargs):
    for ax in (plot_ax, ):
        for axis in ax.xaxis, ax.yaxis:
            axis.set_minor_locator(ticker.AutoMinorLocator(2))

    x, y, z = data

    if "levels" not in kwargs.keys():
        kwargs["levels"] = 999

    contours = plot_ax.contourf(x + dims[0], y, z, zorder=-2, **kwargs)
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


def plot_temp(ax, dims, bcs, data, cbar_ax=None, **kwargs):
    a = dims[0]
    Teq, dT, dV = bcs   
    x, _, T = data

    # temp_norm = colors.Normalize(vmin=Teq-dT, vmax=Teq+dT, clip=False)
    # temp_cmap = cmaps['magma']

    delta=1e-4
    prefact=10

    if dT == 0:
        dT, delta = 0.025 * dV, 5e-4 * dV  # magic numbers, should make proportional to bcs

    avT = np.average(T[x > a])
    cvals  = [
        Teq-dT,Teq-(dT/12.5)*5.,avT-prefact*delta,avT-delta,avT+delta, avT+prefact*delta,Teq+(dT/12.5)*5.,Teq+dT
    ]
    levels = np.concatenate((
        np.linspace(cvals[0], cvals[2], num=100, endpoint=False),
        np.linspace(cvals[2], cvals[5], num=800, endpoint=False), 
        np.linspace(cvals[5], cvals[-1], num=100)
    ))
    print(cvals)

    color_list = ["midnightblue", "#1a61bf", "#006bcf", "#1ea5b4", "orange", "#e65727", "#ce1e41", "maroon"]
    temp_norm = norm(Teq-dT, Teq+dT)
    tuples = list(zip(map(temp_norm,cvals), color_list))
    temp_cmap = colors.LinearSegmentedColormap.from_list("my",tuples,N=10000)

    density_plot(ax, dims, data, cmap=temp_cmap, norm=temp_norm, cbar_ax=cbar_ax, levels=levels, **kwargs)


def plot_veff(ax, dims, bcs, data, cbar_ax=None):
    a = dims[0]
    _, _, dV = bcs
    x, _, V = data

    abs_dV = np.abs(dV) * 1e-3
    av_dV = np.average(V[x > a])

    delta=1e-5
    prefact=10
    
    if dV == 0:
        abs_dV, delta = 7.5e-7, 1e-9  # magic numbers, should make proportional to bcs

    veff_norm=norm(-abs_dV, +abs_dV)
    cvals  = [-abs_dV, -abs_dV/2, av_dV-prefact*delta, av_dV-delta, av_dV+delta, av_dV+prefact*delta, abs_dV/2, abs_dV]

    # color_list = ["midnightblue", "#1a61bf", "#006bcf", "#1ea5b4", "orange", "#e65727", "#ce1e41", "maroon"]
    color_list = [cmaps["viridis"](x) for x in np.linspace(0, 1, 8)]

    tuples = list(zip(map(veff_norm,cvals), color_list))
    veff_cmap = colors.LinearSegmentedColormap.from_list("my",tuples,N=1000000)

    density_plot(ax, dims, data, cmap=veff_cmap, norm=veff_norm, cbar_ax=cbar_ax)
    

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
        x, y, T = datas[it][(0, 1, 2), :]
        T_up = T[(x > a) & (y > 0)]
        T_down = T[(x > a) & (y < 0)]

        inversion[it] = np.max(T_up) - np.min(T_down)
        std[it] = np.sqrt(np.std(T_up)**2 + np.std(T_down)**2)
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
    ax.scatter(dVs, inversion, color=cblue)
    ax.fill_between(dVs, inversion-std, inversion+std, alpha=0.3, color=cblue) # type: ignore
    ax.plot(dVs, inversion, color=cblue)
    ax.set_xlim(left=-6, right=6)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("$\\Delta$V [mV]")
    ax.set_ylabel("T inversion [mK]")
    ax.annotate("phonon-only\nhydrodynamics", (2.5, 1.85), color=cred, size="x-small")

    ax.hlines(1.8, -10, 10, colors=cred, linestyles="dashed", linewidth=1) # type: ignore


def voltage_control_figure(path, dims, Teq, dT, dVs):
    fig, axs = plt.subplots(2, 6, width_ratios=(1, 3, 10, 1, 13, 10), figsize=(15, 6), gridspec_kw={"hspace": 0.05})
    ((cbar_heat,   _, left_heat_ax,   _, _,  right_heat_ax), 
     (cbar_charge, _, left_charge_ax, _, _, right_charge_ax)) = axs

    xlabel, ylabel = "x [μm]", "y [μm]"

    left_charge_ax.set_xlabel(xlabel)
    left_charge_ax.set_ylabel(ylabel)
    
    for ax in left_heat_ax, right_heat_ax, right_charge_ax:
        ax.xaxis.set_ticklabels([])
        ax.yaxis.set_ticklabels([])

    gs = axs[0, 0].get_gridspec()
    for col in (1, 3, 4):
        for ax in axs[:, col]:
            ax.remove()
    fig.tight_layout()

    left_bcs  = (Teq, dT, dVs[0])
    right_bcs = (Teq, dT, dVs[-1])

    datas = [load_data(path + name(dT, dV) + ".npy", dims) for dV in dVs]
    left_temp = datas[0][(0, 1, 2),]
    right_temp = datas[-1][(0, 1, 2),]
    left_veff = datas[0][(0, 1, 3),]
    right_veff = datas[-1][(0, 1, 3),]

    plot_temp(left_heat_ax,  dims, left_bcs,  left_temp, cbar_heat)
    plot_temp(right_heat_ax, dims, right_bcs, right_temp)
    plot_veff(left_charge_ax,  dims, left_bcs,  left_veff, cbar_charge)
    plot_veff(right_charge_ax, dims, right_bcs, right_veff)

    for ax in left_heat_ax, right_heat_ax, left_charge_ax, right_charge_ax:
        ax.xaxis.set_major_locator(ticker.MultipleLocator(4))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(4))
        # ax.minorticks_off()
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(1))
    
    inversion_ax = fig.add_subplot(gs[:, 4])
    inversion_plot(inversion_ax, dims, dVs, datas)
    inversion_ax.xaxis.set_major_locator(ticker.MultipleLocator(3))
    inversion_ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))

    fig.savefig("inversion.png")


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


def debug_integration(path, dims, bcs):
    _, dT, dV = bcs
    variables = load_data(f"{path}{name(dT, dV)}.npy", dims)
    x, y, qx, qy = load_data(f"{path}Q-{name(dT,dV)}.npy", dims, indices=((0, 1, 10, 11),))
    qx, qy = streamlines.tunnel_chamber_symmetrize(qx, qy)

    # xo = get_x_opening(x, dims)
    
    # qx[...], qy[...] = 0, 0
    # qy[:xo, :] = 1
    x0, y0 = 200, 601
    psi_new = streamlines.threepath_integrate(x, y, qx, qy, dims)
    # plt.plot(x[:, y0], psi_new[:, y0], label="three paths average")
    # print("new:", len(psi_new.mask.nonzero()[0]))
    # plt.plot(x[:, y0], psi_new[:, y0]-np.min(psi_new[:,y0]), label="new")
    # plt.plot(y[x0, :], psi_new[x0, :], label="three paths average")
    psi_old = streamlines.trapezoid_integrate(x, y, qx, qy, dims)
    # plt.plot(x[:, y0], psi_old[:, y0], label="trapezoid")
    # print("old:", len(psi_old.mask.nonzero()[0]))
    # plt.plot(x[:, y0], psi_old[:, y0]-np.min(psi_old[:,y0]), label="old")
    # plt.plot(y[x0, :], psi_old[x0, :], label="trapezoid")
    # plt.ylabel("psi")
    plt.ylabel("q")
    plt.xlabel("x [mum]")
    # plt.legend()


    # plt.plot(y[x0, :], qx[x0, :])
    # psi_x, psi_y = np.gradient(psi_old, 0.01)
    # plt.plot(y[x0, :], -psi_x[x0, :])

    # plt.plot(x[:, y0], qy[:, y0])
    # plt.plot(x[:, y0], streamlines.rolling_average(variables[3], 10)[:, y0])
    # plt.plot(x[:, y0], savgol_filter(variables[3], 71, 1)[:, y0], c="k")
    plt.plot(x[:, y0], variables[3, :, y0], c="r", zorder=5)
    # plt.plot(x[:, y0], np.gradient(streamlines.rolling_average(variables[3], 10), 0.01)[0][:, y0])
    # plt.plot(x[:, y0], streamlines.rolling_average(np.gradient(variables[3], 0.01)[0], 10)[:, y0])
    psi_x, psi_y = np.gradient(psi_old, 0.01)
    # plt.plot(x[:, y0], psi_y[:, y0])
    # plt.plot(x[:, y0], streamlines.calculate_q(variables)[0, :, y0])

    # print(f"{np.max(np.abs(psi_new[x0, :]-psi_old[x0, :]))=}")
    # print(f"{np.max(np.abs(psi_new[:, y0]-psi_old[:, y0]))=}")
    plt.savefig("psi.png", dpi=600)


def main(path, dims, bcs):
    a = dims[0]
    _, dT, dV = bcs

    x, y, T = load_data(f"{path}{name(dT, dV)}.npy", dims, indices=((0, 1, 2),))
    print("T:", np.count_nonzero(np.isnan(np.ma.compressed(T))))
    # full_data = load_data(f"{path}{name(dT, dV)}.npy", dims)
    # full_data[2:] = streamlines.rolling_average(full_data[2:], 10)
    # qx, qy = streamlines.calculate_q(full_data)
    # qy = np.ma.masked_invalid(qy)

    temp_fig, (cbar_ax, plot_ax) = tunnel_fig_template()
    plot_temp(plot_ax, dims, bcs, (x, y, T), cbar_ax)

    data = load_data(f"{path}Q-{name(dT,dV)}.npy", dims, indices=((0, 1, 10, 11),))
    assert data.shape[0] == 4

    streamlines.solenoidal_streamplot(plot_ax, data, dims)
    temp_fig.savefig("temperature.pdf")


if __name__ == "__main__":
    plt.style.use("michele.mplstyle")
    font_manager.fontManager.addfont("Helvetica.ttf")
    # heat_flux_profile_vs_voltage("graphiteResults/", 0.025, (-1, 0))
    _dims = (0.5, 1.25, 6, 0.01)
    _bcs = (70, 0.025, 6)
    # _bcs = (70, 0, 1)           
    # debug_integration("graphiteResults/", _dims, _bcs)
    main("graphiteResults/", _dims, _bcs)
