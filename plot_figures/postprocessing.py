"""
Geometry-independent data handling for the FEM results: file names, the Solution container, NaN
filling, and derived quantities. Loading a solution needs a geometry (its mask), so the loader is in
geometry.py; geometry-specific analysis (chamber averages, inversion probes) is in the geometry modules.
"""
import os
from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy.ndimage import distance_transform_edt


def in_rect(xs: np.ndarray, ys: np.ndarray, p1: tuple[float, float], p2: tuple[float, float], eps=0.):
    return (p1[0]-eps <= xs) & (xs <= p2[0]+eps) & (p1[1]-eps <= ys) & (ys <= p2[1]+eps)


def in_circle(xs: np.ndarray, ys: np.ndarray, origin: tuple[float, float], R: float, eps=0.):
    x0, y0 = origin
    return (xs-x0)**2 + (ys-y0)**2 <= (R+eps)**2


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


def probe_average(x, y, T, centre: tuple[float, float], radius: float) -> float:
    """Average of the field T over the circular probe of the given radius around centre, ignoring masked points."""
    return float(np.ma.average(T[in_circle(x, y, centre, radius)]))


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
