import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import tri, axes, cm, colors, ticker, figure
from matplotlib import colormaps as cmaps # type: ignore
from matplotlib import font_manager

from scipy.interpolate import NearestNDInterpolator
# from scipy.ndimage import gaussian_filter

import streamlines

def in_rect(xs, ys, p1, p2, eps=0.):
    return (p1[0]-eps <= xs) & (xs <= p2[0]+eps) & (p1[1]-eps <= ys) & (ys <= p2[1]+eps)


def in_circle(xs, ys, origin, R, eps=0.):
    x0, y0 = origin
    return (xs-x0)**2 + (ys-y0)**2 <= (R+eps)**2


def get_mask(tri, dims, xs, ys, eps=0.):
    a, b, R, d = dims

    tunnel = in_rect(xs, ys, (-a, -b), (a, b), eps)
    tunnel_mask = np.all(tunnel[tri.triangles], axis=-1)
    
    chamber = in_circle(xs, ys, (a+R-d, 0), R, eps)
    chamber_mask = np.all(chamber[tri.triangles], axis=-1)

    # return main_channel | upper_channel | bottom_channel
    return np.logical_not(tunnel_mask | chamber_mask)


def get_dims(path=""):
    with open(path + "dims.csv", newline="") as file:
        reader = csv.reader(file, delimiter=",", quotechar='"')

        _ = reader.__next__()  # read header line
        dims = []
        for row in reader:
            dims += [float(row[0])]
    
    a, b, R, d, viscBound, scaleFactor = dims
    return a, b, R, d


def norm(min, max):
    def _forward(x):
        return np.arctan(x)+np.pi/2

    def _inverse(x):
        return np.tan(x-np.pi/2)

    return colors.FuncNorm((_forward, _inverse), vmin=min,vmax=max) # type: ignore
    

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


def stream_density_plot(dims, data, ax: axes.Axes, cmap, norm):
    x, y, u, v = data.T
    z = np.sqrt(u**2 + v**2)
    triangulation = tri.Triangulation(x,y)
    mask = get_mask(triangulation, dims, x, y)
    triangulation.set_mask(mask)

    ln, wd, (l1, w1, alpha), (l2, w2, beta) = dims
    xs = np.linspace(-l1 * np.cos(alpha), ln, 100)
    ys = np.linspace((w2-wd/2) - l2*np.sin(beta) - w2*np.cos(beta), (wd/2-w1) + l1*np.sin(alpha) + w1*np.cos(alpha), 100)
    xx, yy = np.meshgrid(xs, ys)
    points = np.stack((x, y), axis=1)
    u_int = NearestNDInterpolator(points, u)(xx, yy)
    v_int = NearestNDInterpolator(points, v)(xx, yy)
    no_streamlines = 10
    start_points = np.stack((np.ones(no_streamlines), np.linspace(-wd/2, +wd/2, no_streamlines)), axis=-1)[1:-1]
    sp = ax.streamplot(xs, ys, u_int, v_int, 
        density=10, color="white", linewidth=0.7, arrowsize=0, start_points=start_points, broken_streamlines=False)
    streamlines.streamQuiver(ax, sp, n=3, zorder=3, color="white", scale=40)

    ax.tricontourf(triangulation, z, levels=100, cmap=cmap, norm=norm)
    ax.set_aspect('equal')
    ax.set_ylim(-3, 3)
    ax.set_xlim(-6, 4)


def density_plot(plot_ax, dims, data, cbar_ax=None, **kwargs):
    for ax in (plot_ax, ):
        for axis in ax.xaxis, ax.yaxis:
            axis.set_minor_locator(ticker.AutoMinorLocator(2))

    x, y, z = data

    if "levels" not in kwargs.keys():
        kwargs["levels"] = 999

    contours = plot_ax.contourf(x + dims[0], y, z, **kwargs)
    plot_ax.set_aspect('equal')

    if cbar_ax is not None:
        if "cmap" in kwargs.keys() and "norm" in kwargs.keys():
            plt.colorbar(cm.ScalarMappable(kwargs["norm"], kwargs["cmap"]), cax=cbar_ax)
        else:
            plt.colorbar(contours, cax=cbar_ax)
    
    plot_ax.set_xlabel("x [μm]")
    plot_ax.set_ylabel("y [μm]")


def name(dT, dV):
    return f"dT-{dT}K-dV-{dV}mV"


def plot_temp(ax, dims, bcs, data, cbar_ax=None):
    a = dims[0]
    Teq, dT, _ = bcs
    x, _, T = data

    # temp_norm = colors.Normalize(vmin=Teq-dT, vmax=Teq+dT, clip=False)
    # temp_cmap = cmaps['magma']

    delta=5e-4
    prefact=10

    if dT == 0:
        dT, delta = 0.025, 5e-4  # magic numbers, should make proportional to bcs

    avT = np.average(T[x > a])
    cvals  = [Teq-dT,Teq-(dT/12.5)*5.,avT-prefact*delta,avT-delta,avT+delta,avT+prefact*delta,Teq+(dT/12.5)*5.,Teq+dT]

    color_list = ["midnightblue", "#1a61bf", "#006bcf", "#1ea5b4", "orange", "#e65727", "#ce1e41", "maroon"]
    temp_norm = norm(Teq-dT, Teq+dT)
    tuples = list(zip(map(temp_norm,cvals), color_list))
    temp_cmap = colors.LinearSegmentedColormap.from_list("my",tuples,N=10000)

    density_plot(ax, dims, data, cmap=temp_cmap, norm=temp_norm, cbar_ax=cbar_ax)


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
    vte_all = np.load("Results/" + name(dT, dV) + ".npy")
    nx, ny, nv = vte_all.shape
    vte_all = vte_all.reshape(nx*ny, nv).T

    x, y = vte_all[(0, 1), :]    
    vte_temp = vte_all[(0, 1, 2), :]    
    vte_veff = vte_all[(0, 1, 3), :]

    print("Plotting temperature...")
    temp_fig, (cbar_ax, plot_ax) = tunnel_fig_template()
    plot_temp(plot_ax, dims, bcs, vte_temp, cbar_ax)
    temp_fig.savefig("temperature.png")

    print("Plotting effective potential...")
    veff_fig, (cbar_ax, plot_ax) = tunnel_fig_template()
    plot_veff(plot_ax, dims, bcs, vte_veff, cbar_ax)
    veff_fig.savefig("effective_potential.png")

    ue = np.sqrt(vte_all[4]**2 + vte_all[5]**2)
    vte_ue = x, y, ue
    up = np.sqrt(vte_all[6]**2 + vte_all[7]**2)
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

    datas = [np.load(path + name(dT, dV) + ".npy").T for dV in dVs]
    left_temp = datas[0][(0, 1, 2), :]
    right_temp = datas[-1][(0, 1, 2), :]
    left_veff = datas[0][(0, 1, 3), :]
    right_veff = datas[-1][(0, 1, 3), :]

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


def main(path):
    plt.style.use("michele.mplstyle")
    font_manager.fontManager.addfont("Helvetica.ttf")

    dims = (0.5, 1.25, 6, 0.01)
    a, b, R, d = dims
    Teq, dT = 70, 0.025
    dVs = (-6, -3, 0, 3, 6)
    
    # voltage_control_figure("graphiteMay25Results/", dims, Teq, dT, dVs)
    # for dV in dVs:
    #     plot_all(dims, (Teq, dT, dV))
    dV = dVs[0]
    bcs = (Teq, dT, dV)

    vte_temp = np.load(f"{path}{name(dT, dV)}.npy")[:, :, (0, 1, 2)]
    x, y, T = vte_temp.transpose((2, 0, 1))
    eps = -2e-3
    mask = in_rect(x, y, (-a, -b), (a, b), eps) | in_circle(x, y, (a+R-d, 0), R, eps)
    T = np.ma.masked_array(T, ~mask)
    
    q_all = np.load(f"{path}Q-{name(dT,dV)}.npy")
    q_tot = q_all[:, :, (0, 1, 10, 11)]  # x, y, Qx, Qy
    qx, qy = q_tot[..., 2], q_tot[..., 3]

    temp_fig, (cbar_ax, plot_ax) = tunnel_fig_template()
    plot_temp(plot_ax, dims, bcs, (x, y, T), cbar_ax)

    psi = np.zeros_like(x)
    dx, dy = x[1, 0] - x[0, 0], y[0, 1] - y[0, 0]
    qx, qy = np.nan_to_num(qx), np.nan_to_num(qy)
    tmp = np.cumsum(qx, axis=1) * dy
    psi = tmp - tmp[:, 600:601] - np.cumsum(qy[:, 600:601], axis=0) * dx
    psi = np.ma.masked_array(psi, ~mask)

    lvls = np.array(
        [-6.2495, -6.247, -6.245, -6.24, -6.22, -6.2, -6.1] + 
        [-6, -5.9, -5.8, -5.6, -4.8, -4.0, -3.2, -2.4, -1.6, -0.8,  -0.1]
    ) * 1e-4
    qset = plot_ax.contour(x + a, y, psi, levels=lvls, linewidths=0.5, colors="black", linestyles="solid")
    streamlines.add_arrowheads(qset, x[:, 0], y[0, :], np.stack((qx, qy), axis=-1), 1)
    temp_fig.savefig("temperature.png", dpi=600)

    return qset

    # psi_fig, (cbar_ax, plot_ax) = tunnel_fig_template()
    # psi_min, psi_max = (0.99e-16, 1.01e-16)
    # lvls = np.concatenate((
    #     np.linspace(0, 1e-5, 500, endpoint=False),
    #     np.linspace(0, 1e-3, 101)[1:]
    # ))
    # density_plot(plot_ax, dims, data, cbar_ax, cmap=cmaps["viridis"], norm=colors.Normalize(0, 1e-4))
    # psi_fig.savefig("psi.png")


if __name__ == "__main__":
    import cProfile
    import pstats
    
    with cProfile.Profile() as pr:
        main("Results/")

    stats = pstats.Stats(pr)
    stats.dump_stats(filename="temperature.prof")