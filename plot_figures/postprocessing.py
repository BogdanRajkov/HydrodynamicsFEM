"""
Data loading and analysis for the FEM results: masks, file names, loading
solutions, and derived quantities. No figure styling lives here; drawing
building blocks are in panels.py.
"""
import os
from dataclasses import dataclass
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from scipy.ndimage import distance_transform_edt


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


# file-name prefix of each kind of calculation; the Q and J files add "Q-" / "J-" in front
KIND_PREFIX = {"bifluid": "", "diffusive": "diff-", "mixed": "mixed-"}


def _stem(kind, dT, dV, ue=None, up=None, u0=None) -> str:
    if kind not in KIND_PREFIX:
        raise ValueError(f"unknown kind {kind!r}; expected one of {tuple(KIND_PREFIX)}")
    if kind != "bifluid" and (ue is not None or up is not None):
        raise ValueError("ue/up only apply to bifluid solutions")
    if kind != "mixed" and u0 is not None:
        raise ValueError("u0 only applies to mixed solutions")
    stem = f"{KIND_PREFIX[kind]}dT-{dT}K-dV-{dV}mV"
    if kind == "bifluid" and (ue is not None or up is not None):
        stem += f"-Ue0-{ue}-Up0-{up}"
    elif kind == "mixed":
        stem += f"-U0-{0 if u0 is None else u0}"
    return stem


def solution_files(run_dir, kind, dT, dV, ue=None, up=None, u0=None) -> tuple[str, str, str]:
    """
    Paths of the (main, Q, J) files of one solution in run_dir.
    kind is "bifluid", "diffusive" or "mixed". ue/up are the bifluid inflow velocities
    (omit both for the older links without a velocity suffix); u0 is the mixed one (default 0).
    """
    stem = _stem(kind, dT, dV, ue, up, u0)
    return tuple(os.path.join(run_dir+"/results/", f"{prefix}{stem}.npy") for prefix in ("", "Q-", "J-"))  # type: ignore


@dataclass
class Solution:
    """One solution on the (x, y) grid: temperature T [K], voltage V [mV], heat flux q and charge current j."""
    x: np.ma.MaskedArray
    y: np.ma.MaskedArray
    T: np.ma.MaskedArray
    V: np.ma.MaskedArray
    qx: np.ma.MaskedArray
    qy: np.ma.MaskedArray
    jx: np.ma.MaskedArray
    jy: np.ma.MaskedArray


def _unpack(arr: np.ma.MaskedArray) -> tuple[np.ma.MaskedArray, ...]:
    """Split the first axis into MaskedArrays (iterating a MaskedArray is typed as plain ndarray)."""
    return tuple(cast(np.ma.MaskedArray, a) for a in arr)


def load_solution(files, dims) -> Solution:
    """Load a solution from its (main, Q, J) files, e.g. from solution_files(). V is converted to mV."""
    main, heat, charge = files
    x, y, T, V = _unpack(load_data(main, dims, indices=slice(4)))
    qx, qy = _unpack(load_data(heat, dims, indices=slice(2, 4)))
    jx, jy = _unpack(load_data(charge, dims, indices=slice(2, 4)))
    return Solution(x, y, T, V * 1000, qx, qy, jx, jy)


def chamber_mean(x, z, a):
    """Average of the field z over the chamber (x > a)."""
    return np.average(z[x > a])


def temperature_inversion(x, y, T, a):
    """Hottest point above the axis minus the coldest point below it, in the chamber (x > a), in the units of T."""
    return np.max(T[(x > a) & (y > 0)]) - np.min(T[(x > a) & (y < 0)])


def chamber_centre(dims) -> tuple[float, float]:
    """Centre of the circular chamber in the solution's (x, y) coordinates (the tunnel starts at x = -a)."""
    a, _, R, d = dims
    return a + R - d, 0.


def print_inversion(label, x, y, T, a):
    """Print the temperature inversion in mK and return it."""
    inversion = temperature_inversion(x, y, T, a) * 1000
    print(f"{label}: inversion = {inversion:.3f} mK")
    return inversion


def polar_probe(dims, distance: float, angle: float, radius: float) -> tuple[tuple[float, float], float]:
    """
    The probe ((x0, y0), radius) whose upper centre (probe A) lies the given distance (μm) from the chamber centre,
    at the given angle (degrees) from the axis, measured towards the tunnel. Probe B is its mirror image below the axis.
    """
    cx, cy = chamber_centre(dims)
    theta = np.radians(angle)
    return (cx - distance * np.cos(theta), cy + distance * np.sin(theta)), radius


def probe_average(x, y, T, centre: tuple[float, float], radius: float) -> float:
    """Average of the field T over the circular probe of the given radius around centre, ignoring masked points."""
    return float(np.ma.average(T[in_circle(x, y, centre, radius)]))


def probe_inversion(x, y, T, probe: tuple[tuple[float, float], float]) -> float:
    """
    Temperature difference between two finite-size probes, in the units of T: the average over the upper probe
    (A) minus the average over its mirror image below the axis (B). probe is ((x0, y0), radius) with y0 > 0,
    in the solution's coordinates.
    """
    (x0, y0), radius = probe
    return probe_average(x, y, T, (x0, y0), radius) - probe_average(x, y, T, (x0, -y0), radius)


def print_probe_inversion(label, x, y, T, probe) -> float:
    """Print the probe-averaged temperatures and their difference (the inversion) in mK, and return the inversion in mK."""
    (x0, y0), radius = probe
    av_a, av_b = (probe_average(x, y, T, (x0, s*y0), radius) for s in (1, -1))
    inversion = (av_a - av_b) * 1000
    print(f"{label}: <T>_A = {av_a:.6f} K, <T>_B = {av_b:.6f} K, inversion = {inversion:.3f} mK "
          f"(probes of radius {radius} μm at (x, y) = ({x0:.2f}, ±{y0:.2f}) μm)")
    return inversion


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
