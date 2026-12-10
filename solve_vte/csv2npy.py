import argparse
import csv
import numpy as np

from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

regular_grid_suffix = "-linear-sparse.npy"
triangular_grid_suffix = "-dense.npy"
regular_grid_batch_suffix="-regular-N.npy"
triangular_grid_batch_suffix="-dense-N.npy"

def csv_to_npy(path = "solutions.csv"):
    raw_data = []

    with open(path, newline="") as file:
        reader = csv.reader(file, delimiter=",", quotechar='"')
        _ = reader.__next__()  # skip header line
        for row in reader:
            raw_data += [[float(entry) for entry in row]]

    data = np.array(raw_data)
    np.save(path[:-4] + triangular_grid_suffix, data)
    return data


def get_regular_grid(dims, spacing):
    a, _, R, d = dims
    x, y = np.linspace(-a, a+2*R-d, int((2*a+2*R-d)/spacing + 1)), np.linspace(-R, +R, int(2*R/spacing + 1))
    return np.meshgrid(x, y, sparse=True, indexing="ij")


def get_data_grid(data, spacing):
    """Regular grid covering the bounding box of the data (data has shape (nvars, npoints))."""
    grids = []
    for coord in data[0], data[1]:
        lo = np.floor(coord.min() / spacing) * spacing
        hi = np.ceil(coord.max() / spacing) * spacing
        grids.append(np.linspace(lo, hi, int(round((hi - lo) / spacing)) + 1))
    return np.meshgrid(*grids, sparse=True, indexing="ij")


def interpolate_regular(path, dims, data, method="linear", geometry="tunnel"):
    a, b, R, d = dims
    print(f"{data.shape=}")
    points = data[(0, 1), :].T
    print("Creating interpolator...")
    if method == "linear":
        interpolator = LinearNDInterpolator(points, data[2:, :].T)
    elif method == "nearest":
        interpolator = NearestNDInterpolator(points, data[2:, :].T)
    else:
        raise ValueError("Method should be linear or nearest")

    spacing = 1e-2
    if geometry == "tunnel":
        if b > R:
            raise ValueError("Grid assumes chamber larger than tunnel!")
        xx, yy = get_regular_grid(dims, spacing)
    else:
        xx, yy = get_data_grid(data, spacing)
    print("Interpolating...")
    variables_int = interpolator(xx, yy)
    data = np.empty((xx.shape[0], yy.shape[1], variables_int.shape[2]+2))
    data[:, :, 2:] = variables_int
    data[:, :, 0] = xx
    data[:, :, 1] = yy
    np.save(path[:-4]+"-sparse-linear.npy", data)
    return data


def split_calculation(path, dims, spacing, nbatches):
    a, _, R, d = dims
    delimiters = np.linspace(-a, a+2*R-d, nbatches+1)
    xx, yy = get_regular_grid(dims, spacing)
    grid_indices = np.searchsorted(xx[:, 0], delimiters, side="right")
    if grid_indices[0] == 1:
        grid_indices[0] = 0

    data = np.load(path[:-4] + triangular_grid_suffix).T
    xgrid = data[0]
    


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--geometry", choices=["tunnel", "star", "bottle"], default="tunnel")
    args = parser.parse_args()
    dims = (0.5, 1.25, 6, 0.01)
    # split_calculation(args.path, dims, 1e-2, 5)
    data = csv_to_npy(args.path).T
    interpolate_regular(args.path, dims, data, geometry=args.geometry)