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


def get_dims(path=""):
    with open(path + "dims.csv", newline="") as file:
        reader = csv.reader(file, delimiter=",", quotechar='"')

        header = reader.__next__()  # read header line
        dims = []
        for row in reader:
            dims += [float(row[0])]
    
    a, b, R, d, viscBound, scaleFactor = dims
    return a, b, R, d
    

def get_triangulation(a, b, R, d, data):
    x, y, z = data
    triangulation = tri.Triangulation(x,y)
    in_rect = (x > -a) & (x < a) & (y > -b) & (y < b)
    in_circle = (x-a-R+d)**2 + y**2 < R**2
    rect_mask = np.all(in_rect[triangulation.triangles], axis=-1)
    circle_mask = np.all(in_circle[triangulation.triangles], axis=-1)
    rect_tri = tri.Triangulation(x, y, triangulation.triangles, np.logical_not(rect_mask | circle_mask))
    plt.tricontourf(rect_tri, z, levels=1000)
    plt.colorbar()
    plt.gca().set_aspect('equal')
    plt.show()

a, b, R, d = get_dims("./")
csv_to_npy("./")
data = np.load("solutions.npy")
x, y, T, V, uex, uey, upx, upy = data.T
z = np.sqrt(upx**2 + upy**2)
get_triangulation(a, b, R, d, (x, y, z))
