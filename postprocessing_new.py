import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import tri

def csv_to_npy(path = ""):
    raw_data = []

    with open(path + "solutions.csv", newline="") as file:
        reader = csv.reader(file, delimiter=",", quotechar='"')
        _ = reader.__next__()  # skip header line
        for row in reader:
            raw_data += [[float(entry) for entry in row]]

    data = np.array(raw_data)
    np.save("solutions", data)

def get_triangulation(a, b, R, data):
    x, y, T, V, uex, uey, upx, upy = data.T
    print('T min bottom half: ', T[y < 0].min())
    print('T max upper  half: ', T[y > 0].max())
    triangulation = tri.Triangulation(x,y)
    in_rect = (x > -a) & (x < a) & (y > -b) & (y < b)
    in_circle = (x-a-R)**2 + y**2 < R**2
    rect_mask = np.all(in_rect[triangulation.triangles], axis=-1)
    circle_mask = np.all(in_circle[triangulation.triangles], axis=-1)
    rect_tri = tri.Triangulation(x, y, triangulation.triangles, np.logical_not(rect_mask | circle_mask))
    plt.tricontourf(rect_tri, T, levels=1000)
    plt.colorbar()
    plt.gca().set_aspect('equal')
    plt.show()

a, b, R = 0.25, 0.625, 0.5
# csv_to_npy(f"/scratch/br414/HydrodynamicsFEM/pdcoo2/a-0.25-b-0.625-R-0.5-temp/")
get_triangulation(a, b, R, np.load("solutions.npy"))
