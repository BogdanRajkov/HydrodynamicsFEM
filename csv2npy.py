import argparse
import csv
import numpy as np

from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator


def csv_to_npy(path = "solutions.csv"):
    raw_data = []

    with open(path, newline="") as file:
        reader = csv.reader(file, delimiter=",", quotechar='"')
        _ = reader.__next__()  # skip header line
        for row in reader:
            raw_data += [[float(entry) for entry in row]]

    data = np.array(raw_data)
    np.save(path[:-4] + "-dense.npy", data)
    return data


def grid_downsample(path, dims, data):
    a, b, R, d = dims
    print(f"{data.shape=}")
    points = data[(0, 1), :].T
    print("Creating interpolator...")
    interpolator = LinearNDInterpolator(points, data[2:, :].T)
    # interpolator = NearestNDInterpolator(points, data[2:, :].T)

    spacing = 1e-2
    if b > R:
        raise ValueError("Grid assumes chamber larger than tunnel!")
    x, y = np.linspace(-a, a+2*R-d, int((2*a+2*R-d)/spacing + 1)), np.linspace(-R, +R, int(2*R/spacing + 1))
    xx, yy = np.meshgrid(x, y, sparse=True, indexing="ij")
    print("Interpolating...")
    variables_int = interpolator(xx, yy)
    data = np.empty((xx.shape[0], yy.shape[1], variables_int.shape[2]+2))
    data[:, :, 2:] = variables_int
    data[:, :, 0] = xx
    data[:, :, 1] = yy
    np.save(path[:-4]+"-sparse-linear.npy", data)
    return data

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    data = csv_to_npy(args.path).T
    grid_downsample(args.path, (0.5, 1.25, 6, 0.01), data)