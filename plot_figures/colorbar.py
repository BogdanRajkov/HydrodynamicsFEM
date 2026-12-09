import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

from matplotlib import colors, ticker, cm, colorbar, axes
from typing import Any, Callable, Type, Literal
from matplotlib import font_manager

# import cmocean
# import palettable.cartocolors.diverging as div
# import palettable


def get_cvals(eq, bc, div, av, delta, prefactor):
    return [eq-bc, eq-bc/div, av-prefactor*delta*bc/12.5, av-delta*bc/12.5, av+delta*bc/12.5, av+prefactor*delta*bc/12.5, eq+bc/div, eq+bc]


def cmap_norm_levels(clrs: np.ndarray | list[str], cvals, norm_class: Type[colors.Normalize]=colors.Normalize, nclrs=None, draft=False):
    norm = norm_class(vmin=cvals[0], vmax=cvals[-1], clip=True)

    assert len(clrs) == len(cvals)
    if isinstance(cvals, np.ndarray):
        cvals = list(cvals)
    if sorted(cvals) != cvals:
        raise ValueError(f"Colors must be sorted! Adjust delta and prefactor. {cvals=}")

    nlevels = 100
    if nclrs is None:
        nclrs = 1000000
    # nclrs = 300000000
    if draft:
        # levels = ticker.AutoLocator()
        nlevels = 1
        nclrs = 1000
    if norm_class == colors.LogNorm:
        space = np.logspace
    else:
        space = np.linspace
    levels = []
    for c1, c2 in zip(cvals[:-1], cvals[1:]):
        levels += list(space(c1, c2, nlevels, endpoint=False))
    levels = ticker.FixedLocator(levels)  # type: ignore
    tuples: Any = list(zip(map(norm,cvals), clrs))
    cmap = colors.LinearSegmentedColormap.from_list("my", tuples, N=nclrs)

    # return cmap, norm, levels
    return {"cmap": cmap, "norm": norm, "locator": levels}


def simple_colorbar(ax: axes.Axes, clrs, cvals: list[float], ticks: tuple[float, ...] | None=None, formatter: Callable[[float | str], str]=str, norm_class: Type[colors.Normalize]=colors.Normalize, title: str | None=None, title_loc: Literal["left", "center", "right"]="left"):
    color_kwargs = cmap_norm_levels(clrs, cvals, norm_class=norm_class)
    vmin, vmax = cvals[0], cvals[-1]
    plt.colorbar(cm.ScalarMappable(cmap=color_kwargs["cmap"], norm=color_kwargs["norm"]), cax=ax)
    if ticks is None:
        ticks = vmin, vmax
    labels: tuple[str, ...] = tuple(formatter(x) for x in ticks)
    ax.set_yticks(ticks, labels=labels, size="medium")
    if title is not None:
        ax.set_title(title, pad=10, loc=title_loc)  # type:ignore


def discrete_colorbar(ax, clrs):
    nclrs = len(clrs)
    cmap = colors.LinearSegmentedColormap.from_list("", clrs, nclrs)
    bounds: Any = np.linspace(0, nclrs, nclrs+1)
    norm = colors.BoundaryNorm(bounds, nclrs)
    colorbar.Colorbar(ax, cmap=cmap, norm=norm, spacing="proportional", ticks=bounds, boundaries=bounds)


def fancy_colorbar(ax: axes.Axes, clrs, cvals: list[float], formatter: Callable[[float | str], str]=str):
    simple_colorbar(ax, clrs, cvals, formatter=formatter)
    t1, t2 = ax.get_yticklabels(minor=False)
    # t1.set_color(clrs[0])
    # t2.set_color(clrs[-1])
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


def nested_colorbars(root_ax: axes.Axes, naxes, clrs, cvals, **kwargs):
    # ticks, ticklabels, tick colors for each axes
    root_ax.set_frame_on(False)
    root_ax.tick_params(
        which="both",
    )
    if "title" in kwargs.keys():
        root_ax.set_ylabel(kwargs["title"], size="medium", labelpad=5)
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
        start, end = (it, len(cvals)-it) if "indices" not in kwargs.keys() else kwargs["indices"][it]
        formatter: Callable[[float | str], str] = str if "label_formatter" not in kwargs.keys() else kwargs["label_formatter"]
        fancy_colorbar(ax, clrs[start:end], cvals[start:end], formatter=formatter)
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
    nested_colorbars(ax, 3, temp_colors, get_cvals(70, 12.5, 2.5, 70, 0.04, 10), title="Temperature")
    # discrete_colorbar(ax, cmaps["viridis"](np.linspace(0, 1, 8)))
    _fig.savefig("colorbar.svg")