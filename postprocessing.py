import numpy as np
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt
from matplotlib import axes, cm, colors, ticker, text
from matplotlib.contour import QuadContourSet
from matplotlib.patches import Rectangle, Circle
from typing import Any

c_red, c_green, c_blue, c_yellow = np.array([
        [206,  30,  65],
        [ 96, 172,  63],
        [ 26,  97, 191],
        [255, 213,  79]
    ])/255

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


def name(dT, dV):
    return f"dT-{dT}K-dV-{dV}mV"


def name_w_velocities(dT, dV, ue, up):
    return f"dT-{dT}K-dV-{dV}mV-Ue0-{ue}-Up0-{up}"


def load_data(path, dims, indices: Any=slice(None), eps=-2e-3) -> np.ma.MaskedArray[tuple[int, int, int], np.dtype[np.float64]]:
    data = np.moveaxis(np.load(path), -1, 0)
    nvar = data.shape[0] - 2
    for it in range(nvar):
        chamber = data[0, :, 0] > dims[0]
        data[2+it, chamber] = fill_nan_with_closest(data[2+it, chamber])
        data[2+it, ~chamber] = fill_nan_with_closest(data[2+it, ~chamber])
    x, y = data[:2]
    mask_2d = get_mask(dims, x, y, eps)
    mask_3d = np.concatenate((
        np.zeros((2,) + x.shape, dtype=bool),
        np.tile(mask_2d, reps=(nvar,)+(1,)*len(mask_2d.shape))
    ))
    masked_data = np.ma.masked_array(data, mask_3d)
    return masked_data[indices]


def fill_nan_with_closest(arr: np.ma.masked_array):
    """
    Replace NaN values in an array with the closest non-NaN values.

    Parameters:
        arr (np.ndarray): Input array (may contain NaNs).

    Returns:
        np.ndarray: Array with NaNs replaced by closest non-NaN values.
    """
    if np.all(np.isnan(arr)):
        raise ValueError("Array is all NaN; cannot fill.")
    
    mask = np.isnan(arr)  # True where values are valid (non-NaN)
    _, indices = distance_transform_edt(
        mask,  # Compute distance from NaNs to non-NaNs
        return_indices=True
    )  # type:ignore
    
    # Replace NaNs using the closest valid values
    return arr[tuple(indices)]


def setup_sketch(plot_ax: axes.Axes, dims, probe_dims):
    a, b, R, d = dims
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
    # plot_ax.spines['left'].set_position(('outward', 0))
    plot_ax.spines["bottom"].set_position("center")
    plot_ax.spines["right"].set_visible(False)
    plot_ax.spines["top"].set_visible(False)
    
    plot_ax.annotate("$x\\ [\\mathrm{\\mu m}]$", (9, 0.7))
    plot_ax.annotate("$y\\ [\\mathrm{\\mu m}]$", (0.5, 5.5))
    # plot_ax.annotate("C", (xc, yc), (2, 2), arrowprops={})
    plot_ax.annotate("probe", (xc+rc*3**0.5/2, yc+rc/2), (4, 2.5), arrowprops={"width": 0.4, "headwidth": 3, "color": "k", "headlength": 3})
    plot_ax.scatter(xc, yc, marker="x", s=10, color="k", linewidths=1)

    plot_ax.set_aspect(1)
    plot_ax.set_xticks(np.arange(2, 14, 2))
    plot_ax.set_yticks(np.arange(-6, 8, 2))


def symmetrize_scalar(z, z_av):
    dz = z-z_av
    return (dz - dz[..., ::-1])/2 + z_av


def calculate_vorticity(x, y, qx, qy):
    vort = np.ma.zeros_like(qx)
    dx, dy = x[1, 0] - x[0, 0], y[0, 1] - y[0, 0]
    
    for y_it in range(qy.shape[1]):
        for slc in np.ma.clump_unmasked(qy[:, y_it]):
            vort[slc, y_it] += np.gradient(qy[slc, y_it], dx)
    
    for x_it in range(qx.shape[0]):
        for slc in np.ma.clump_unmasked(qx[x_it, :]):
            vort[x_it, slc] -= np.gradient(qx[x_it, slc], dy)

    return vort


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


def calculate_inversion(xy, Ts, point):
    def _calc_single_snapshot(data, point):
        center, radius = point
        x, y, T = data
        in_circle = (x-center[0])**2 + (y-center[1])**2 < radius**2
        return np.max(T[in_circle]), np.min(T[in_circle]), np.average(T[in_circle]), np.std(T[in_circle])

    x, y = xy
    print(f"{len(Ts)=}")
    out: dict[str, Any] = {"max-min": ([], []), "average+std": ([], [])}
    for T in Ts:
        A = point
        B = ((point[0][0], -point[0][1]), point[1])
        max_up, min_up, av_up, std_up = _calc_single_snapshot((x, y, T), A)
        max_dn, min_dn, av_dn, std_dn = _calc_single_snapshot((x, y, T), B)
        out["max-min"][0].append(max_up-min_dn)
        out["max-min"][1].append(min_up-max_dn)
        out["average+std"][0].append(av_up-av_dn)
        out["average+std"][1].append(np.sqrt(std_up**2+std_dn**2))
    out["max-min"] = np.array(out["max-min"])
    out["average+std"] = np.array(out["average+std"])

    return out


def density_plot(plot_ax: axes.Axes, dims, data, cbar_ax: axes.Axes | None=None, **kwargs):
    x, y, z = data

    if "levels" not in kwargs.keys():
        kwargs["levels"] = 999

    xp = x + dims[0]
    contours = plot_ax.contourf(xp, y, z, zorder=-2, **kwargs)
    # contours = plot_ax.contourf(xp, y, z, zorder=-2, **kwargs)
    plot_ax.set_rasterization_zorder(-1)
    plot_ax.patch.set_facecolor("none")
    plot_ax.set_aspect("equal")

    if cbar_ax is not None:
        if "cmap" in kwargs.keys() and "norm" in kwargs.keys():
            plt.colorbar(cm.ScalarMappable(kwargs["norm"], kwargs["cmap"]), cax=cbar_ax)
        else:
            plt.colorbar(contours, cax=cbar_ax)
        cbar_ax.yaxis.set_ticks_position("left")

    for axis in (plot_ax.xaxis, plot_ax.yaxis):
        axis.set_major_locator(ticker.MultipleLocator(4))
        axis.set_minor_locator(ticker.MultipleLocator(1))
    plot_ax.set_xlabel("x (μm)")
    plot_ax.set_ylabel("y (μm)")

    return contours


def add_boundary_conditions(ax: axes.Axes, dims: tuple[float, ...], bcs: tuple[float, ...], clr: tuple[str, str] | str="black", bg: tuple[float, float]=(0, 1)):
    a, b, R, _ = dims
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
    kwargs: dict[str, Any] = {"fontweight": "bold", "ha": "left", "size": "medium"}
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


def add_bar(ax: axes.Axes, dims: tuple[float,...]):
    ax.set_clip_on(False)
    a, b, R, d = dims
    x, y, length = 2*(a+R)-d-0.2, a-R, 2
    ax.hlines(y, x-length, x, linewidth=2, color="k")
    ax.annotate(f"{length} μm", (x, y-0.3), ha="right", va="top")  # , size="x-small")
