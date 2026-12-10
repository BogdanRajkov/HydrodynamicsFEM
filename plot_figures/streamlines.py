"""
Geometry-independent streamline tools: smoothing a flux field, integrating its stream function, and
arrowheads on contour lines. Each geometry module builds its streamplot from these.
"""
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import scipy
import scipy.integrate
from matplotlib.contour import QuadContourSet
from numpy import ma
from scipy.interpolate import interpn

fieldType = ma.MaskedArray[tuple[int, int], np.dtype[np.float64]]

def rolling_average(z: fieldType, n: int=4) -> fieldType:
    use_mask = isinstance(z, ma.MaskedArray)
    if use_mask:
        orig_mask = z.mask
        assert ~np.any(np.isnan(z))
        z = np.ma.filled(np.copy(z), np.nan)  # type:ignore
    else:
        orig_mask = False
    z_padded = np.pad(z, ((0, 0),) * (z.ndim-2) + ((n, n+1),) * 2, mode="constant", constant_values=np.nan)
    out = np.empty(z.shape + ((2*n+1)**2,))
    for i in range(-n, n+1):
        for j in range(-n, n+1):
            curr = (i+n)*(2*n+1)+(j+n)
            if i**2 + j**2 <= n**2:
                out[..., curr] = z_padded[..., n+i:-n-1+i, n+j:-n-1+j]
            else:
                out[..., curr] = np.nan
    mean = np.nanmean(out, axis=-1)
    if use_mask:
        return np.ma.masked_where(orig_mask, mean)
    return mean


def smooth_flux(ux, uy, smooth: bool | int):
    """
    The flux (ux, uy) averaged over a disc of radius smooth grid points (True: 4), or unchanged for False.
    (bool is a subclass of int, so True/False have to be told apart from an int radius.)
    """
    if not isinstance(smooth, int):
        raise TypeError("smooth must be a bool or an int radius")
    if smooth is False:
        return ux, uy
    radius = 4 if smooth is True else smooth
    return rolling_average(ux, radius), rolling_average(uy, radius)


def trapezoid_integrate(x, y, qx, qy, dims=None):
    mid = x.shape[1] // 2
    psi = np.zeros_like(x)
    dx, dy = x[1, 0] - x[0, 0], y[0, 1] - y[0, 0]
    mask = qx.mask
    qx, qy = qx.filled(0), qy.filled(0)
    tmp = scipy.integrate.cumulative_trapezoid(qx, dx=dy, axis=1, initial=0)
    psi = tmp - tmp[:, mid:mid+1] - scipy.integrate.cumulative_trapezoid(qy[:, mid:mid+1], dx=dx, axis=0, initial=0) 
    # np.cumsum(qy[:, 600:601], axis=0) * dx
    psi = np.ma.masked_array(psi, mask)

    return psi


def add_arrowheads(contours: QuadContourSet, x, y, q, arrowlength: float=0.1,
                   keep: Callable[[np.ndarray, np.ndarray], np.ndarray] | None=None,
                   vertical_lines: bool=False, **kwargs):
    """
    Arrowheads on the lines of a contour set, pointing along the vector field q (shape (nx, ny, 2) on the grid
    x (nx,), y (ny,)). Placed either at the points of each line furthest in the directions given by angles
    (kwargs["angles"], radians) or where each line crosses the x values in kwargs["xs"] (exactly one of the two).
    keep(px, py) -> bool array can drop arrows at some positions (e.g. where they would be cramped). With
    vertical_lines, a nearly vertical line gets a single arrow, where it is closest to y = 0 (lines across the
    tunnel of the tunnel geometry), and keep is not applied to it.
    """
    paths = contours.get_paths()
    ax = contours.axes

    use_angles, use_xs = "angles" in kwargs, "xs" in kwargs
    angles, xs = kwargs.pop("angles", None), kwargs.pop("xs", None)
    assert use_angles != use_xs  # xor

    narrows = angles.shape[0] if use_angles else xs.shape[0]
    positions: ma.MaskedArray = ma.empty((len(paths), narrows, 2))
    # orientation: ma.MaskedArray = ma.empty((len(paths)*narrows, 2))
    for it, path in enumerate(paths):
        vertices: np.ndarray[np.dtype[float]] = path.vertices  # type:ignore
        nvertices: int = vertices.shape[0]
        if nvertices == 0:
            positions[it] = ma.masked
            continue
        if vertical_lines and np.var(vertices[:, 0]) < 0.01:
            # vertical line (across the tunnel)
            positions[it, 0] = vertices[np.argmin(np.abs(vertices[:,1]))]
            positions[it, 1:] = ma.masked
            continue

        if use_angles:
            pos_it = np.argmax(vertices[:, 0] * np.cos(angles)[:, np.newaxis] + vertices[:, 1] * np.sin(angles)[:, np.newaxis], axis=-1)
            positions[it] = vertices[pos_it]
        
        if use_xs:
            positions[it] = vertices[
                np.argmin(np.abs(vertices[:, 0] - xs[:, np.newaxis]), axis=-1)
            ]

        if keep is not None:
            positions[it, ~keep(positions[it, :, 0].data, positions[it, :, 1].data)] = ma.masked

    positions = positions.reshape((-1, 2))
    if np.all(positions.mask):
        return

    # now get arrow orientations by interpolating the vector field q
    # x and y must have shapes (nx,), (ny,) -- these are grid points
    # q must have a shape (nx, ny, 2) -- vector field q at each point on the grid
    # arrow_pos must have a shape (narrows, 2) -- x, y coords for each arrow
    assert positions.mask is np.False_ or np.all(positions.mask[:, 0] == positions.mask[:, 1])  # type:ignore
    positions = np.stack((
        positions[:, 0].compressed(), positions[:, 1].compressed()
    ), axis=1)  # type:ignore
    normalised_q = q/np.linalg.norm(q, axis=-1)[..., np.newaxis]
    q_int = interpn((x, y), normalised_q, positions, method="linear")
    colors = contours.colorizer.to_rgba(contours.cvalues)  # type:ignore
    # lw: float = contours.get_linewidth()[0] # type:ignore

    unit = "inches"

    ax.quiver(
        positions[:, 0], positions[:, 1], 
        q_int[:, 0], q_int[:, 1],
        color=colors, zorder=2, pivot="mid",
        scale=1/arrowlength, scale_units=unit,
        minlength=0.8, minshaft=0.9,
        width=arrowlength/5, units=unit, headaxislength=5, **kwargs
    )


def test():
    t = np.linspace(0, 3)
    x, y = np.meshgrid(t, t, indexing="ij")  # "ij" so vec_field has shape (nx, ny, 2)
    z = x**2 + y**2
    vec_field = np.stack((-y, x), axis=-1)
    qset = plt.contour(x, y, z, levels=np.linspace(0.5, 4, 8)**2)
    plt.contourf(x, y, z)
    add_arrowheads(qset, t, t, vec_field, angles=np.array([np.pi/4]))
    plt.colorbar()
    plt.savefig("test.png", dpi=500)
    return qset

# transparency in the chamber, full in the tunnel
if __name__ == "__main__":
    test()