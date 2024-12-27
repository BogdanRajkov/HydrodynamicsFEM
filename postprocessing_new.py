import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import tri

def csv_to_npy():
    raw_data = []

    with open("solutions.csv", newline="") as file:
        reader = csv.reader(file, delimiter=",", quotechar='"')
        _ = reader.__next__()  # skip header line
        for row in reader:
            raw_data += [[float(entry) for entry in row]]

    data = np.array(raw_data)
    np.save("solutions", data)

def get_triangulation(a, b, R, data):
    x, y, T, V, uex, uey, upx, upy = data.T
    triangulation = tri.Triangulation(x,y)
    in_rect = (x > -a) & (x < a) & (y > -b) & (y < b)
    in_circle = (x-a-R+0.2)**2 + y**2 < R**2
    rect_mask = np.all(in_rect[triangulation.triangles], axis=-1)
    circle_mask = np.all(in_circle[triangulation.triangles], axis=-1)
    rect_tri = tri.Triangulation(x, y, triangulation.triangles, np.logical_not(rect_mask | circle_mask))
    plt.tricontourf(rect_tri, T)
    plt.colorbar()
    plt.gca().set_aspect('equal')
    plt.show()

get_triangulation(1, 1, 1, np.load("solutions.npy"))