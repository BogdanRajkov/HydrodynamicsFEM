import argparse
import csv
import numpy as np


def csv_to_npy(path = "solutions.csv"):
    raw_data = []

    with open(path, newline="") as file:
        reader = csv.reader(file, delimiter=",", quotechar='"')
        _ = reader.__next__()  # skip header line
        for row in reader:
            raw_data += [[float(entry) for entry in row]]

    data = np.array(raw_data)
    np.save(path[:-4] + ".npy", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    csv_to_npy(args.path)