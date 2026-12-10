"""
The "bottle" geometry: a rectangle of length l2 and width w2 whose left end narrows into a centred neck of
length l1 and width w1, the same shape as solve_vte/geometry_bottle.wl with dims {15, 9} (neck l/5 by w/3;
the small fillets at the inner corners are ignored here). Its Geometry class, its streamlines, and its
figures, ported from the VHE_viscous_backflow plotting code (sf2 is its Supplementary Fig. 2).

Coordinates: the device spans 0 <= x <= l2, 0 <= y <= w2 (no x offset); the neck is 0 <= x <= l1,
(w2-w1)/2 <= y <= (w2+w1)/2.
"""
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from colorbar import cmap_norm_levels, simple_colorbar
from geometry import Geometry
from matplotlib import gridspec, ticker
from panels import c_blue, c_red, density_plot
from postprocessing import in_rect
from streamlines import add_arrowheads, smooth_flux, trapezoid_integrate

STYLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "publication.mplstyle")
MILLI = 1e3  # W -> mW


@dataclass(frozen=True)
class Bottle(Geometry):
    l1: float = 3
    l2: float = 15
    w1: float = 3
    w2: float = 9
    mask_eps: ClassVar[float] = -2e-3
    default_nlines: ClassVar[int] = 5

    def extent(self):
        return (0., 0.), (self.l2, self.w2)

    def mask(self, x, y, eps=None):
        eps = self.mask_eps if eps is None else eps
        l1, l2, w1, w2 = self.l1, self.l2, self.w1, self.w2
        return ~(
            in_rect(x, y, (0, 0), (l2, w2), eps)
            & ~in_rect(x, y, (-eps, -eps),          (l1-eps, (w2-w1)/2-eps), eps=0)
            & ~in_rect(x, y, (-eps, (w1+w2)/2+eps), (l1-eps, w2+eps),        eps=0)
        )

    def format_axes(self, ax):
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(ticker.MultipleLocator(3))
            axis.set_minor_locator(ticker.MultipleLocator(1))

    def streamplot(self, ax, x, y, ux, uy, *, nlines: int | None=None, color="black", line_scale: float=1.0,
                   smooth: bool | int=True, integration_method: Callable[..., np.ma.MaskedArray]=trapezoid_integrate):
        """
        nlines streamlines of the flux (ux, uy), with arrowheads halfway along the neck and halfway along the body.
        The stream function is integrated through the middle row (y = w2/2), which runs through the neck. Its range
        is taken along the single line x = (l1 + l2)/2, because it is noisy near the corners, where the flux is
        singular; the levels are the centres of nlines equal bins of that range.
        """
        nlines = self.default_nlines if nlines is None else nlines
        ux, uy = smooth_flux(ux, uy, smooth)
        psi = integration_method(x, y, ux, uy)

        choose_x = np.argmin(np.abs(x[:, 0] - (self.l1 + self.l2)/2))
        psi_min, psi_max = np.min(psi[choose_x]), np.max(psi[choose_x])
        lvls = np.linspace(psi_min, psi_max, 2*nlines + 1)[1::2]

        qset = ax.contour(x, y, psi, levels=lvls, linewidths=line_scale, colors=color, linestyles="solid")
        add_arrowheads(qset, x[:, 0], y[0, :], np.stack((ux, uy), axis=-1),
                       arrowlength=line_scale*0.07, xs=np.array([self.l1, self.l1 + self.l2])/2)
        return psi


# ---data from VHE_viscous_backflow---
def vhe_heat_flux(data) -> tuple[np.ma.MaskedArray, ...]:
    """
    (x, y, qx, qy) from a loaded VHE solution (columns x, y, T, q_drift_x, q_drift_y, q_grad_x, q_grad_y, in W/um^2),
    with q = q_drift + q_grad in mW/um^2.
    """
    x, y = data[:2]
    return x, y, (data[3] + data[5]) * MILLI, (data[4] + data[6]) * MILLI


def vhe_section(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(y, q_drift_x, q_grad_x) along a vertical line, from a VHE *-dense.npy cross-section file."""
    data = np.moveaxis(np.load(path), -1, 0)
    return data[0], data[2], data[4]


# ---figures---
def sf2(data_dir, geometry: Bottle = Bottle(), draft=False, savepath="sf2.svg"):
    """
    Supplementary Fig. 2 of the VHE paper: the viscous heat flux |Q| with streamlines in the bottle geometry for
    no-slip (a) and slipping (b) boundaries, and Q_x across the device at x = 1.5 um (inside the neck) and
    x = 9 um for no-slip, frictionless and LLW = 0.002 um boundaries (c).

    data_dir holds the VHE solutions: stream_PRX_{noslip,slipping}-sparse-linear.npy (2D) and
    stream_PRX_{noslip,slipping,LL}_{1d5,9}-dense.npy (cross sections at x = 1.5 and 9 um).
    """
    path2d = os.path.join(data_dir, "stream_PRX_{boundary}-sparse-linear.npy")
    path1d = os.path.join(data_dir, "stream_PRX_{boundary}_{x}-dense.npy")
    l1, w1, w2 = geometry.l1, geometry.w1, geometry.w2

    with plt.style.context(STYLE), plt.rc_context({"font.size": 8, "axes.labelpad": 5}):
        w_device, w_cbar, w_across = 1, 0.05, 1
        fig = plt.figure(figsize=(7, 7), layout="compressed")
        gs = gridspec.GridSpec(
            2, 3, width_ratios=[w_device, w_cbar, w_across],
            figure=fig, wspace=0.1, hspace=0
        )

        # colormap and colorbars
        qmax = 6
        cbar_kwargs: dict[str, Any] = {}
        cbar_kwargs["title"] = r"$|\mathbf{Q}|\ \left(\frac{\rm mW}{\rm \mu m^2}\right)$"
        cbar_kwargs["title_loc"] = "center"
        cbar_kwargs["formatter"] = lambda x: f"{int(x) if x >= 1 else x}"
        cbar_kwargs["ticks"] = range(7)
        ncolors = 20
        clrs = [mpl.colormaps["nipy_spectral"](x) for x in np.linspace(0, 1, ncolors+1)][:-1]
        cvals = list(np.linspace(0, qmax, ncolors))
        color_kwargs = cmap_norm_levels(clrs, cvals, draft=draft)

        for row in range(2):
            simple_colorbar(fig.add_subplot(gs[row, 1]), clrs, cvals, **cbar_kwargs)

        clip_mask = slice(1, -1)  # remove weird edge effects
        titles = {"noslip": "Viscous heat flux - no-slip boundaries", "slipping": "Viscous heat flux - slipping boundaries"}
        for row, (boundary, letter) in enumerate((("noslip", "a"), ("slipping", "b"))):
            ax = fig.add_subplot(gs[row, 0])
            x, y, qx, qy = vhe_heat_flux(geometry.load(path2d.format(boundary=boundary)))
            contours = density_plot(ax, geometry, (x, y, np.ma.sqrt(qx**2 + qy**2)), extend="both", **color_kwargs)
            contours.cmap.set_over(clrs[-1])
            geometry.streamplot(ax, x[clip_mask], y[clip_mask], qx[clip_mask], qy[clip_mask], smooth=False, color="white")
            ax.set_title(titles[boundary])
            ax.annotate(rf"$\mathbf{{{letter}}}$", xy=(0.5, 8.5), va="top", ha="left")
            geometry.format_axes(ax)

        boundaries = "noslip", "slipping", "LL"
        xs = 1.5, 9
        x_labels = "1d5", "9"
        kwargs_dict: dict[str, dict[str, Any]] = {
            "LL": {"c": c_red, "lw": 2, "ls": ":", "label": r"$LLW = 0.002 \mathrm{\mu m}$"},
            "noslip": {"c": c_blue, "lw": 2, "ls": "-", "label": "no-slip boundaries"},
            "slipping": {"c": "orange", "lw": 2, "ls": "-", "label": "frictionless boundaries"}
        }
        across_ax = fig.add_subplot(gs[:, 2])
        for boundary in boundaries:
            for x_across, label in zip(xs, x_labels):
                y, q_drift_x, q_grad_x = vhe_section(path1d.format(boundary=boundary, x=label))
                qx = np.ma.masked_array(q_drift_x + q_grad_x) * MILLI
                if x_across < l1:
                    # inside the neck: drop the points beyond its walls
                    qx[y < ((w2-w1)/2 + 0.01)] = np.ma.masked
                    qx[y > ((w2+w1)/2 - 0.01)] = np.ma.masked
                across_ax.plot(y[clip_mask], qx[clip_mask], **kwargs_dict[boundary])
                kwargs_dict[boundary].pop("label", None)
        across_ax.set_xlim(0, w2)
        across_ax.set_ylim(0, qmax)
        across_ax.xaxis.set_major_locator(ticker.MultipleLocator(3))
        across_ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
        across_ax.annotate(r"$\mathbf{c}$", xy=(0.5, 5.8), va="top", ha="left")
        across_ax.set_xlabel("y (μm)")
        across_ax.set_ylabel(r"$Q^x\ \left(\frac{\rm mW}{\rm \mu m^2}\right)$", labelpad=5)
        div_pos, offset = 2.4, 0.1
        across_ax.hlines(div_pos, 0, w2, colors="gray", linestyles="dashed", lw=0.5)
        across_ax.annotate(r"$x = 9 \mathrm{\mu m}$", xy=(8.7, div_pos-2*offset), va="top", ha="right")
        across_ax.annotate(r"$x = 1.5 \mathrm{\mu m}$", xy=(8.7, qmax-2*offset), va="top", ha="right")
        across_ax.legend(handlelength=2.5)

        fig.savefig(savepath)
    return fig


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Supplementary Fig. 2 (bottle geometry) from VHE solution files")
    parser.add_argument("data_dir", help="directory with the stream_PRX_* files (VHE_viscous_backflow/sf2_data)")
    parser.add_argument("--out", default="sf2.svg")
    args = parser.parse_args()
    sf2(args.data_dir, savepath=args.out)
