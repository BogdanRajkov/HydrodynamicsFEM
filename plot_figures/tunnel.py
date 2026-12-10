"""
Figure functions: each one builds, saves and returns one figure.

Shared pieces live elsewhere: data loading and analysis in postprocessing.py,
drawing building blocks (panels, colour scales, colorbars, axis formatting)
in panels.py. Most device figures start from device_grid() and then add
their own titles, labels and annotations to the returned axes before saving.
"""
import dataclasses
import os

import matplotlib.pyplot as plt
import numpy as np

import panels
import postprocessing
import streamlines
from colorbar import cmap_norm_levels
from postprocessing import load_data, load_solution, solution_files


def device_grid(solutions, dims, bcs, *, rows=("heat", "charge"), draft=False, lines=None, figsize=None,
                volt_scale=panels.VOLT_WIDE, volt_shift=True, volt_cbar_indices=((0, 11), (1, 10)), frame=False,
                centers=None):
    """
    Grid of device panels: one column per solution and one row per entry of rows
    ("heat": T with heat-flux streamlines, "charge": V with charge-current streamlines),
    with the colorbars in column 0, so axs[row][1:] are the device panels.

    solutions are Solution objects or (main, Q, J) file triples (see solution_files).
    lines gives the streamline counts (tunnel, chamber) per column.
    centers gives, per column, the (T, V) the colour scales are centred on; by default each column's own
    chamber average, so pass the same values to colour several figures identically.
    Nothing is saved: the caller adds titles, boundary conditions etc. to axs, then saves.
    """
    sols = [s if isinstance(s, postprocessing.Solution) else load_solution(s, dims) for s in solutions]
    nrows, ncols = len(rows), len(sols) + 1
    if figsize is None:
        figsize = (3*ncols - 2, 2.8*nrows)
    if lines is None:
        lines = ((2, 3),) * len(sols)
    fig, axs = plt.subplots(
        nrows, ncols, figsize=figsize, squeeze=False, layout="constrained",
        gridspec_kw={"hspace": 0.05, "wspace": 0.05}, width_ratios=(1,) + (7,)*len(sols),
    )

    Teq, dT, _ = bcs
    for r, kind in enumerate(rows):
        for col, (sol, nl) in enumerate(zip(sols, lines), start=1):
            if kind == "heat":
                panels.heat_panel(axs[r][col], sol, dims, Teq, dT, draft=draft, nlines=nl,
                                  center=None if centers is None else centers[col-1][0])
            elif kind == "charge":
                panels.charge_panel(axs[r][col], sol, dims, draft=draft, nlines=nl, scale=volt_scale, shift=volt_shift,
                                    center=None if centers is None else centers[col-1][1])
            else:
                raise ValueError(f"unknown row kind {kind!r}")
        if kind == "heat":
            panels.temp_colorbar(axs[r][0], Teq, dT)
        else:
            panels.volt_colorbar(axs[r][0], scale=volt_scale, indices=volt_cbar_indices)

    panels.format_device_axes(axs[:, 1:], dims, frame=frame)
    return fig, axs


# ---device figures built on device_grid---
def vte_vs_dte(path, dims, bcs, draft=False, savepath="vte_vs_dte.svg"):
    _, dT, dV = bcs
    files = [solution_files(path, "bifluid", dT, dV, 0, 0), solution_files(path, "diffusive", dT, dV)]
    fig, axs = device_grid(files, dims, bcs, draft=draft)
    panels.add_boundary_conditions(axs[0][1], dims, bcs)
    axs[0][1].set_title("VTE")
    axs[0][2].set_title("DTE")
    fig.savefig(savepath, dpi=1000)
    return fig, axs


def figure_4(dims, bcs, draft=False, savepath="figure.png"):
    _, dT, dV = bcs
    el, hole = "graphite/strongElDoped", "graphite/weakHoleDoped"
    files = [solution_files(el, "bifluid", dT, dV, 0, 0), solution_files(hole, "bifluid", dT, dV, 0, 0), solution_files(el, "diffusive", dT, dV)]
    fig, axs = device_grid(files, dims, bcs, draft=draft)
    fig.savefig(savepath, dpi=1000)
    return fig, axs


def dte_figure(dims, bcs, draft=False, savepath="figure.png"):
    _, dT, dV = bcs
    runs = ("graphite/strongElDoped", "graphite/weakHoleDoped")
    files = [solution_files(run, "diffusive", dT, dV) for run in runs]
    fig, axs = device_grid(files, dims, bcs, draft=draft, lines=((2, 3), (1, 2)))
    fig.savefig(savepath, dpi=1000)
    return fig, axs


CONVERGENCE_RUNS = (
    ("runs/convergenceTest/351xk-27xq", "351xk-27xq"),
    ("runs/convergenceTest/405xk-27xq", "405xk-27xq"),
)


def convergence_test(dims, bcs, draft=False, savepath="convergence_test.svg",
                     probe_distance=5.5, probe_angle=20., probe_radius=0.5, runs=CONVERGENCE_RUNS, colour_bcs=None):
    """
    Compare the bifluid VTE solution with boundary conditions bcs = (Teq, dT, dV) for several runs, one column each.
    runs is a sequence of (run directory, column title); by default the two convergenceTest runs (351xk-27xq,
    405xk-27xq). The colour scales are centred on the chamber averages of each run's solution for colour_bcs
    (default bcs), so figures made for different bcs can share exactly the same colour bars.
    The temperature inversion is the difference between the temperatures averaged over two finite-size probes,
    A above and B below the axis, which are outlined on the temperature panels. Probe A is centred probe_distance
    (μm) from the chamber centre, probe_angle degrees from the axis towards the tunnel, and B is its mirror image
    (see postprocessing.polar_probe). The inversion is printed below each column, in mK, and the two averages are
    printed to the console.
    """
    probe = postprocessing.polar_probe(dims, probe_distance, probe_angle, probe_radius)
    _, dT, dV = bcs
    sols = [load_solution(solution_files(f"{run}", "bifluid", dT, dV, 0, 0), dims) for run, _ in runs]
    colour_bcs = bcs if colour_bcs is None else colour_bcs
    colour_sols = sols if colour_bcs == bcs else [
        load_solution(solution_files(f"{run}", "bifluid", colour_bcs[1], colour_bcs[2], 0, 0), dims) for run, _ in runs
    ]
    centers = [(postprocessing.chamber_mean(s.x, s.T, dims[0]), postprocessing.chamber_mean(s.x, s.V, dims[0]))
               for s in colour_sols]
    fig, axs = device_grid(sols, dims, colour_bcs, draft=draft, centers=centers)

    for col, ((_, title), sol) in enumerate(zip(runs, sols), start=1):
        inversion = postprocessing.print_probe_inversion(title, sol.x, sol.y, sol.T, probe)
        panels.add_probes(axs[0][col], dims, probe)
        axs[0][col].set_title(title, size="medium")
        panels.add_boundary_conditions(axs[0][col], dims, bcs)
        axs[1][col].text(0.5, -0.08, f"{inversion:.3f}", transform=axs[1][col].transAxes, ha="center", va="top")
    axs[1][0].text(0.0, -0.08, "$\\Delta T_{inv}$ [mK]", transform=axs[1][0].transAxes, ha="left", va="top")

    fig.savefig(savepath, bbox_inches="tight")
    return fig, axs


def vte_only(path, dims, bcs, draft=False, savepath=None):
    """Single VTE solution from the results directory path; saved as vte_only_<run name>.png by default."""
    _, dT, dV = bcs
    run = os.path.basename(os.path.dirname(os.path.normpath(path)))
    sol = load_solution(solution_files(path, "bifluid", dT, dV, 0, 0), dims)
    postprocessing.print_inversion(run, sol.x, sol.y, sol.T, dims[0])

    fig, axs = device_grid([sol], dims, bcs, draft=draft, figsize=(3.5, 5),
                           volt_scale=panels.VOLT_NARROW, volt_shift=False, volt_cbar_indices=((0, 7), (1, 6)))
    panels.add_boundary_conditions(axs[0][1], dims, bcs)

    fig.savefig(savepath or f"vte_only_{run}.png", dpi=500)
    return fig, axs


def single_fluid_vs_bifluid(dims: tuple[float, ...], bcs: tuple[float, ...], savepath="single-fluid-v3.png"):
    _, dT, dV = bcs
    el, hole = "graphite/weakElDoped", "graphite/weakHoleDoped"
    single = lambda run: solution_files(run, "mixed", dT, dV, u0=0)
    bifluid = lambda run: solution_files(run, "bifluid", dT, dV, 0, 0)
    vhe = tuple(os.path.join("graphiteVHE", f"{prefix}dT-{dT}K-U-0.npy") for prefix in ("", "Q-", "J-"))
    fig, axs = device_grid([single(el), single(hole), bifluid(el), bifluid(hole), vhe], dims, bcs, rows=("heat",))

    titles = (
        "$\\mathbf{a})$ single fluid VTE, e$^-$ doped",
        "$\\mathbf{b})$ single fluid VTE, h$^+$ doped",
        "$\\mathbf{c})$ bifluid VTE, e$^-$ doped",
        "$\\mathbf{d})$ bifluid VTE, h$^+$ doped",
        "$\\mathbf{e})$ VHE, undoped",
    )
    for ax, title in zip(axs[0][1:], titles):
        ax.set_title(title, size="medium")
        panels.add_boundary_conditions(ax, dims, bcs)

    fig.savefig(savepath, dpi=400)
    return fig, axs


def no_momentum_dissipation(dims: tuple[float, ...], bcs: tuple[float, ...], savepath=None):
    _, dT, dV = bcs
    el, hole = (solution_files(f"noMomentumDissipation/{doping}", "bifluid", dT, dV, 0, 0) for doping in ("strongElDoped", "weakHoleDoped"))
    fig, axs = device_grid([el, hole], dims, bcs)

    titles = (
        "$\\mathbf{a})$ e$^-$ doped",
        "$\\mathbf{b})$ h$^+$ doped"
    )
    for ax, title in zip(axs[0][1:], titles):
        ax.set_title(title, size="medium")
        panels.add_boundary_conditions(ax, dims, bcs)

    if savepath is not None:
        fig.savefig(savepath, dpi=400)
    return fig, axs


# ---device figures with their own layout---
def voltage_control_figure(path, dims, Teq, dT, fig_dVs, inv_dVs, draft=False, frame=True, savepath="inversion.svg"):
    """
    Heat (top) and charge (bottom) panels for each dV in fig_dVs, each superposed on the dV = 0
    solution, plus the temperature inversion vs dV for inv_dVs in the right-hand column.
    """
    a = dims[0]
    ncols = len(fig_dVs) + 2
    fig = plt.figure(figsize=(12, 5.2*11/10), layout="compressed")
    gridspec = fig.add_gridspec(2, ncols, width_ratios=(1,) + (2.5,)*len(fig_dVs) + (3,), hspace=0.1, wspace=0.1)
    axs = [[fig.add_subplot(gridspec[row, col]) for col in range(1, ncols-1)] for row in range(2)]
    delta = panels.delta_t*dT/12.5

    base = load_solution(solution_files(path, "bifluid", dT, 0), dims)
    for col, dV in enumerate(fig_dVs):
        sol = load_solution(solution_files(path, "bifluid", dT, dV), dims)
        # colour scales are centred on the dV solution alone, before superposing the dV = 0 one
        avT, avV = postprocessing.chamber_mean(sol.x, sol.T, a), postprocessing.chamber_mean(sol.x, sol.V, a)
        sol = dataclasses.replace(
            sol, T=sol.T + base.T - Teq, V=sol.V + base.V,
            qx=sol.qx + base.qx, qy=sol.qy + base.qy, jx=sol.jx + base.jx, jy=sol.jy + base.jy,
        )
        panels.heat_panel(axs[0][col], sol, dims, Teq, dT, draft=draft, delta=delta, center=avT)
        panels.charge_panel(axs[1][col], sol, dims, draft=draft, center=avV, nclrs=300000000 if dV == 0 else None)
        panels.add_boundary_conditions(axs[0][col], dims, (Teq, dT, dV))
    panels.format_device_axes(axs, dims, frame=frame)

    ax_inversion = fig.add_subplot(gridspec[:, -1])
    datas = [load_data(solution_files(path, "bifluid", dT, dV)[0], dims, indices=slice(3)) for dV in inv_dVs]
    panels.inversion_plot(ax_inversion, dims, inv_dVs, datas)

    ax_cbar_temp = fig.add_subplot(gridspec[0, 0])
    ax_cbar_temp.axis("off")
    panels.temp_colorbar(ax_cbar_temp.inset_axes((3/8, 0, 5/8, 1)), Teq, dT, delta=delta)
    panels.volt_colorbar(fig.add_subplot(gridspec[1, 0]), indices=((0, 11), (1, 10), (3, 8)))

    fig.savefig(savepath, dpi=1000)
    return fig


def single_panel(path, dims, bcs, draft=False, savepath="single_panel.svg"):
    a = dims[0]
    Teq, dT, dV = bcs
    main, heat, _ = solution_files(path, "bifluid", dT, dV)
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    x, y, T = load_data(main, dims, indices=slice(3))
    qx, qy = load_data(heat, dims, indices=slice(2, 4))
    panels.field_panel(ax, dims, x, y, T, (qx, qy), panels.temp_style(Teq, dT, postprocessing.chamber_mean(x, T, a), draft=draft))
    postprocessing.print_inversion(path, x, y, T, a)
    fig.savefig(savepath)
    return fig


def flow_icon(path, dims, bcs, kind="heat", savepath=None, line_color="#fff6d8", line_scale=2.0, nlines=(1, 3), draft=False):
    """
    Bare, label-free picture of one flow for use as an icon: the temperature ("heat") or voltage ("charge") field
    of the bifluid solution with bcs = (Teq, dT, dV) in the run path, with its streamlines in line_color and no
    colorbars, text or scale bar. Saved with a transparent background; by default as flow_icon_<kind>.svg.
    """
    if kind not in ("heat", "charge"):
        raise ValueError(f"unknown kind {kind!r}")
    Teq, dT, dV = bcs
    sol = load_solution(solution_files(path, "bifluid", dT, dV, 0, 0), dims)
    fig, ax = plt.subplots(1, 1, figsize=(3, 3))
    if kind == "heat":
        style = panels.temp_style(Teq, dT, postprocessing.chamber_mean(sol.x, sol.T, dims[0]), draft=draft)
        panels.density_plot(ax, dims, (sol.x, sol.y, sol.T), extend="both", **style)
        flux = (sol.qx, sol.qy)
    else:
        style = panels.volt_style(postprocessing.chamber_mean(sol.x, sol.V, dims[0]), draft=draft)
        panels.density_plot(ax, dims, (sol.x, sol.y, sol.V), extend="both", **style)
        flux = (sol.jx, sol.jy)
    streamlines.solenoidal_streamplot(ax, (sol.x, sol.y, *flux), dims, smooth=False, line_scale=line_scale,
                                      color=line_color, nlines=nlines)
    ax.axis("off")
    fig.savefig(savepath or f"flow_icon_{kind}.svg", bbox_inches="tight", pad_inches=0.02, transparent=True)
    return fig


def no_net_charge_current(path, dims, bcs, draft=False, savepath="no_net_charge_current.png"):
    """Charge-current streamlines of the dT solution plus the multiple of the dV solution that cancels the net current."""
    a = dims[0]
    _, dT, dV = bcs
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    data = load_data(solution_files(path, "bifluid", dT, 0, 0, 0)[2], dims, indices=slice(4))
    x, y, jT = data[0], data[1], data[2:4]
    jV = load_data(solution_files(path, "bifluid", 0, dV, 0, 0)[2], dims, indices=slice(2, 4))
    jT_flux = np.sum(jT[1, :, 500][x[:, 0] < a])
    jV_flux = np.sum(jV[1, :, 500][x[:, 0] < a])
    scale = - jT_flux/jV_flux
    j = jT + scale * jV
    print(f"voltage multiple for zero net current: {scale}")
    streamlines.solenoidal_streamplot(ax, (x, y, j[0], j[1]), dims)
    mask = (~postprocessing.get_mask(dims, x, y)).astype(float)
    ax.contourf(x+a, y, mask, alpha=0.3, cmap="gray")
    fig.savefig(savepath)
    return fig


def plot_divergence(bcs, dims, savepath=None):
    _, dT, dV = bcs
    x, y, qx, qy = load_data(solution_files("./graphite/strongElDoped", "bifluid", dT, dV)[2], dims, indices=slice(4))
    div = postprocessing.calculate_divergence(x, y, qx, qy)

    fig, ax = plt.subplots(1, 1)
    panels.density_plot(ax, dims, (x, y, div), **cmap_norm_levels(panels.vorticity_colors, panels.vorticity_cvals))
    fig.savefig(savepath or f"div_dT-{dT}K-dV-{dV}mV.png")
    return fig


# ---line plots---
def heat_flux_profile_vs_voltage(path, dims, dT, dVs, savepath="q.png"):
    fig, ax = plt.subplots(1, 1)

    for dV in dVs:
        x, qy = load_data(solution_files(path, "bifluid", dT, dV)[1], dims, indices=((0, 11),))
        ax.plot(x[200:, 600], qy[200:, 600], label=f"{dV} mV")

    ax.legend()
    ax.hlines(0, 0, 15, color="k", zorder=0)
    ax.set_xlim(2, 12.5)
    ax.set_ylim(top=1e-6)
    fig.savefig(savepath)
    return fig


def test_mean_value_property(dims, bcs, savepath="mean_value.pdf"):
    """Deviation of the probe-averaged voltage from its value at the probe centre, vs probe radius, for VTE and DTE."""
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
        x, y, V = load_data(path, dims, indices=((0, 1, 3),))
        x += dims[0]
        V *= 1e6
        Vav = np.empty_like(rs)
        for it, r in enumerate(rs):
            Vav[it] = np.average(V[(x-x[xc,yc])**2 + (y-y[xc,yc])**2 <= r**2])
        ax.plot(rs, Vav-Vav[0], label=label, color=c)

    setup_ax = ax.inset_axes((0.05, 0.45, 0.45, 0.45))
    panels.setup_sketch(setup_ax, dims, probe_dims=(x[xc,yc], y[xc,yc], 0.7))

    ax.set_xlim(0, 0.8)
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlabel("probe radius $r_p$ [$\\rm \\mu m$]")
    ax.set_ylabel("$\\langle V_{\\rm eff}\\rangle_{\\rm probe} - V_{\\rm eff}(x_p, y_p)\\ [\\rm \\mu V]$")
    ax.legend(loc=(0.85, 0.13))
    ax.annotate(f"Probe center: $(x_p, y_p) = ({x[xc,yc]:.1f}\\ \\mathrm{{\\mu m}}, {y[xc,yc]:.1f}\\ \\mathrm{{\\mu m}})$", (0.31, 0.05))
    fig.savefig(savepath, dpi=600)
    return fig


if __name__ == "__main__":
    plt.style.use("publication.mplstyle")
    _dims = (0.5, 1.25, 6, 0.01)
    _bcs = (70, 0.1, -1)
    _dT, _dV = 0.1, 0
    convergence_test(_dims, _bcs)
