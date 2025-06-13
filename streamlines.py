import numpy as np
from numpy import ma
import matplotlib.pyplot as plt
from matplotlib.contour import QuadContourSet
import scipy
import scipy.interpolate

def streamQuiver(ax,sp,*args,spacing=None,n=5,**kwargs):
    """ Plot arrows from streamplot data  
    The number of arrows per streamline is controlled either by `spacing` or by `n`.
    See `lines_to_arrows`.
    """
    def curve_coord(line):
        """ return curvilinear coordinate """
        x=line[:,0]
        y=line[:,1]
        s     = np.zeros(x.shape)
        s[1:] = np.sqrt((x[1:]-x[0:-1])**2+ (y[1:]-y[0:-1])**2)
        s     = np.cumsum(s)                                  
        return s

    def curve_extract(line,spacing,offset=None):
        """ Extract points at equidistant space along a curve"""
        x=line[:,0]
        y=line[:,1]
        if offset is None:
            offset=spacing/2
        # Computing curvilinear length
        s = curve_coord(line)
        offset=np.mod(offset,s[-1]) # making sure we always get one point
        # New (equidistant) curvilinear coordinate
        sExtract=np.arange(offset,s[-1],spacing)
        # Interpolating based on new curvilinear coordinate
        xx=np.interp(sExtract,s,x)
        yy=np.interp(sExtract,s,y)
        return np.array([xx,yy]).T

    def seg_to_lines(seg):
        """ Convert a list of segments to a list of lines """ 
        def extract_continuous(i):
            x=[]
            y=[]
            # Special case, we have only 1 segment remaining:
            if i==len(seg)-1:
                x.append(seg[i][0,0])
                y.append(seg[i][0,1])
                x.append(seg[i][1,0])
                y.append(seg[i][1,1])
                return i,x,y
            # Looping on continuous segment
            while i<len(seg)-1:
                # Adding our start point
                x.append(seg[i][0,0])
                y.append(seg[i][0,1])
                # Checking whether next segment continues our line
                Continuous= all(seg[i][1,:]==seg[i+1][0,:])
                if not Continuous:
                    # We add our end point then
                    x.append(seg[i][1,0])
                    y.append(seg[i][1,1])
                    break
                elif i==len(seg)-2:
                    # we add the last segment
                    x.append(seg[i+1][0,0])
                    y.append(seg[i+1][0,1])
                    x.append(seg[i+1][1,0])
                    y.append(seg[i+1][1,1])
                i=i+1
            return i,x,y
        lines=[]
        i=0
        while i<len(seg):
            iEnd,x,y=extract_continuous(i)
            lines.append(np.array( [x,y] ).T)
            i=iEnd+1
        return lines

    def lines_to_arrows(lines,n=5,spacing=None,normalize=True):
        """ Extract "streamlines" arrows from a set of lines 
        Either: `n` arrows per line
            or an arrow every `spacing` distance
        If `normalize` is true, the arrows have a unit length
        """
        if spacing is None:
            # if n is provided we estimate the spacing based on each curve lenght)
            spacing = [ curve_coord(x)[-1]/n for x in lines]
        try:
            len(spacing)
        except:  # noqa: E722
            spacing=[spacing]*len(lines)

        lines_s=[curve_extract(x,spacing=sp,offset=sp/2)         for x,sp in zip(lines,spacing)]
        lines_e=[curve_extract(x,spacing=sp,offset=sp/2+0.01*sp) for x,sp in zip(lines,spacing)]
        arrow_x  = [x[i,0] for x in lines_s for i in range(len(x))]
        arrow_y  = [x[i,1] for x in lines_s for i in range(len(x))]
        arrow_dx = [le[i,0]-ls[i,0] for ls,le in zip(lines_s,lines_e) for i in range(len(ls))]
        arrow_dy = [le[i,1]-ls[i,1] for ls,le in zip(lines_s,lines_e) for i in range(len(ls))]

        if normalize:
            dn = [ np.sqrt(ddx**2 + ddy**2) for ddx,ddy in zip(arrow_dx,arrow_dy)]
            arrow_dx = [ddx/ddn for ddx,ddn in zip(arrow_dx,dn)] 
            arrow_dy = [ddy/ddn for ddy,ddn in zip(arrow_dy,dn)] 
        return  arrow_x,arrow_y,arrow_dx,arrow_dy 

    # --- Main body of streamQuiver
    # Extracting lines
    seg   = sp.lines.get_segments() # list of (2, 2) numpy arrays
    lines = seg_to_lines(seg)       # list of (N,2) numpy arrays
    # Convert lines to arrows
    ar_x, ar_y, ar_dx, ar_dy = lines_to_arrows(lines,spacing=spacing,n=n,normalize=True)
    # Plot arrows
    qv=ax.quiver(ar_x, ar_y, ar_dx, ar_dy, *args, angles='xy', **kwargs)
    return qv


def integrate_potential(x, y, qx, qy, psi, xm, ym, set_gauge=False):
    mask = xm[:, np.newaxis] & ym[np.newaxis, :]
    dx, dy = x[1, 0] - x[0, 0], y[0, 1] - y[0, 0]
    psi[mask] = np.cumsum(qx, axis=1) * dy - np.cumsum(qy, axis=0) * dx


def solenoidal_streamlines():
    pass
    # q_all = np.load(f"{path}Q-{name(dT,dV)}.npy")
    # q_tot = q_all[:, :, (0, 1, 10, 11)]  # x, y, Qx, Qy
    # x, y, qx, qy = q_tot[..., 0], q_tot[..., 1], q_tot[..., 2], q_tot[..., 3]
    # qx, qy = np.nan_to_num(qx), np.nan_to_num(qy)
    # dx, dy = x[1, 0] - x[0, 0], y[0, 1] - y[0, 0]
    # psi = np.cumsum(qx, axis=0) * dy - np.cumsum(qy, axis=1) * dx
    # data = np.stack((x, y, psi), axis=-1)
    # data = data.reshape((data.shape[0] * data.shape[1], -1)).T

    # x, y, eps = data[0], data[1], -2e-3
    # mask = in_rect(x, y, (-a, -b), (a, b), eps) | in_circle(x, y, (a+R-d, 0), R, eps)
    # data = data[:, mask]

    # psi_fig, (cbar_ax, plot_ax) = tunnel_fig_template()
    # psi_min, psi_max = (0.99e-16, 1.01e-16)
    # density_plot(plot_ax, dims, data, cbar_ax)
    # psi_fig.savefig("psi.png")


def add_arrowheads(contours: QuadContourSet, x, y, q, narrows: int, arrowlength: float = 0.1):
    paths = contours.get_paths()
    ax = contours.axes
    
    # midpoints will serve as arrow positions
    midpoints: ma.MaskedArray = ma.empty((len(paths)*narrows, 2))
    # orientation: ma.MaskedArray = ma.empty((len(paths)*narrows, 2))
    for it, path in enumerate(paths):
        vertices: np.ndarray[np.dtype[float]] = path.vertices  # type:ignore
        nvertices: int = vertices.shape[0]
        if nvertices == 0:
            midpoints[it] = ma.masked
            # orientation[it] = ma.masked
        else:
            midpoints[it] = vertices[nvertices // 2]
            # orientation[it] = vertices[nvertices // 2 + 1] - vertices[nvertices // 2]

    # now get arrow orientations by interpolating the vector field q
    # x and y must have shapes (nx,), (ny,) -- these are grid points
    # q must have a shape (nx, ny, 2) -- vector field q at each point on the grid
    # arrow_pos must have a shape (narrows, 2) -- x, y coords for each arrow
    normalised_q = q/np.linalg.norm(q, axis=-1)[..., np.newaxis]
    q_int = ma.array(
        scipy.interpolate.interpn((x, y), normalised_q, midpoints, method="nearest"),
        mask = midpoints.mask
    )
    colors = contours.colorizer.to_rgba(contours.cvalues)  # type:ignore
    lw: float = contours.get_linewidth()[0] # type:ignore

    print(q_int)

    unit = "inches"

    ax.quiver(
        midpoints[:, 0], midpoints[:, 1], 
        q_int[:, 0], q_int[:, 1],
        color=colors, zorder=2, pivot="mid",
        scale=1/arrowlength, scale_units=unit,
        minlength=0.8, minshaft=0.9,
        width=arrowlength/5, units=unit, headaxislength=5
    )


def test():
    t = np.linspace(0, 3)
    x, y = np.meshgrid(t, t)
    z = x**2 + y**2
    vec_field = np.stack((-y, x), axis=-1)
    qset = plt.contour(x, y, z, levels=np.linspace(0.5, 4, 8)**2)
    add_arrowheads(qset, t, t, vec_field, 1)
    plt.colorbar()
    plt.savefig("test.png", dpi=500)
    return qset


if __name__ == "__main__":
    test()