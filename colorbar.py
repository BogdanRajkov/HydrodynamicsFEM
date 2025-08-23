import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

from matplotlib import colors, ticker, cm, colorbar, axes
from typing import Any, Callable
from matplotlib import font_manager

# import cmocean
# import palettable.cartocolors.diverging as div
# import palettable


def get_cvals(eq, bc, div, av, delta, prefactor):
    return [eq-bc, eq-bc/div, av-prefactor*delta, av-delta, av+delta, av+prefactor*delta, eq+bc/div, eq+bc]


def cmap_norm_levels(clrs: np.ndarray | list[str], cvals, draft=False):
    norm = colors.Normalize(vmin=cvals[0], vmax=cvals[-1], clip=True)

    cvals = list(cvals)
    assert len(clrs) == len(cvals)
    if sorted(cvals) != cvals:
        raise ValueError(f"Colors must be sorted! Adjust delta and prefactor. {cvals=}")

    nlevels = 100
    # nclrs = 500000
    nclrs = 30000000
    if draft:
        # levels = ticker.AutoLocator()
        nlevels = 1
        nclrs = 1000
    levels = ticker.FixedLocator(np.reshape(np.linspace(cvals[:-1], cvals[1:], num=nlevels, endpoint=False).T, shape=-1))  # type: ignore
    tuples: Any = list(zip(map(norm,cvals), clrs))
    cmap = colors.LinearSegmentedColormap.from_list("my", tuples, N=nclrs)

    return cmap, norm, levels


def discrete_colorbar(ax, clrs):
    nclrs = len(clrs)
    cmap = colors.LinearSegmentedColormap.from_list("", clrs, nclrs)
    bounds: Any = np.linspace(0, nclrs, nclrs+1)
    norm = colors.BoundaryNorm(bounds, nclrs)
    colorbar.Colorbar(ax, cmap=cmap, norm=norm, spacing="proportional", ticks=bounds, boundaries=bounds)


def full_colorbar(ax: axes.Axes, clrs, cvals: list[float], labels: tuple[float, ...] | None=None, formatter: Callable[[float | str], str]=str):
    stuff = cmap_norm_levels(clrs, cvals)
    vmin, vmax = cvals[0], cvals[-1]
    plt.colorbar(cm.ScalarMappable(cmap=stuff[0], norm=stuff[1]), cax=ax)
    # ax.set_yticks([vmin, (vmin+vmax)/2, vmax])
    if labels is None:
        labels = vmin, vmax
    labels_str: tuple[str, ...] = tuple(formatter(x) for x in labels)
    ax.set_yticks([vmin, vmax], labels=labels_str)
    t1, t2 = ax.get_yticklabels(minor=False)
    t1.set_color(clrs[0])
    t2.set_color(clrs[-1])
    return ax
    

cmaps = mpl.colormaps
charge_cmap = cmaps["viridis"]
# charge_cmap = cmocean.cm.cmap_d["curl"]
# charge_cmap = div.Temps_7.get_mpl_colormap()  # type:ignore
# charge_cmap = palettable.cubehelix.red_16.get_mpl_colormap()
charge_colors = np.array([charge_cmap(x) for x in np.linspace(0, 1, 8)])
temp_colors = ["midnightblue", "#1a61bf", "#006bcf", "#1ea5b4", "orange", "#e65727", "#ce1e41", "maroon"]


def create_cbar_axes(root_ax: axes.Axes, naxes: int, rel_widths: tuple[int, int]=(2, 1)):
    w1, w2 = rel_widths
    total_width = naxes * w1 + (naxes - 1) * w2

    axs: list[axes.Axes] = []

    for it in range(naxes):
        x0, y0, width, height = it*(w1+w2)/total_width, it/(2*naxes), w1/total_width, (naxes-it)/naxes
        axs.append(root_ax.inset_axes((x0, y0, width, height)))

    return axs


def plot_colorbars(root_ax: axes.Axes, naxes, colors, cvals, **kwargs):
    # ticks, ticklabels, tick colors for each axes
    root_ax.set_frame_on(False)
    if "title" in kwargs.keys():
        root_ax.set_ylabel(kwargs["title"], size="medium")
    create_kwargs: dict[str, Any] = {}
    if "rel_widths" in kwargs.keys():
        create_kwargs["rel_widths"] = kwargs["rel_widths"]
    axs = create_cbar_axes(root_ax, naxes, **create_kwargs)

    tick_kwargs: dict[str, bool] = {}
    for key in ("bottom", "top", "left", "right"):
        tick_kwargs[key] = False
        tick_kwargs["label" + key] = False
    root_ax.tick_params(axis="both", which="both", **tick_kwargs)
    for it, ax in enumerate(axs):
        labels = None if "labels" not in kwargs.keys() else kwargs["labels"][it]
        start, end = (it, len(cvals)-it) if "indices" not in kwargs.keys() else kwargs["indices"][it]
        formatter: Callable[[float | str], str] = str if "label_formatter" not in kwargs.keys() else kwargs["label_formatter"]
        full_colorbar(ax, colors[start:end], cvals[start:end], labels=labels, formatter=formatter)
        ax.tick_params(axis="both", which="minor", **tick_kwargs)


if __name__ == "__main__":
    plt.style.use("michele.mplstyle")
    font_manager.fontManager.addfont("Helvetica.ttf")
    # fig = plt.figure(figsize=(1.5, 5.3))
    # fig1, fig2 = fig.subfigures(2, 1)
    # temp(fig1)
    # charge(fig2)
    _fig, ax = plt.subplots(1, 1, figsize=(1, 4))
    # def _label_formatter()
    plot_colorbars(ax, 3, temp_colors, get_cvals(70, 12.5, 2.5, 70, 0.04, 10), title="Temperature")
    # discrete_colorbar(ax, cmaps["viridis"](np.linspace(0, 1, 8)))
    _fig.savefig("colorbar.svg")