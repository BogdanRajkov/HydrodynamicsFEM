import numpy as np
import matplotlib.pyplot as plt

plt.style.use("~/scripts/jenny.mplstyle")
from matplotlib import font_manager
font_manager.fontManager.addfont('/mnt/home/jcoulter/scripts/Helvetica.ttf')
plt.rcParams['font.family'] = 'Helvetica'

x,y = np.loadtxt("kappaTest2.dat",unpack=True)

plt.loglog(x,y,color='cornflowerblue',marker='x')
plt.ylim(1e2,7000)
plt.xlim(1e-7,1e-2)
plt.ylabel("$\kappa$")
plt.xlabel("Boundary Length [m]")
plt.savefig("plot.png",dpi=150, bbox_inches="tight")
