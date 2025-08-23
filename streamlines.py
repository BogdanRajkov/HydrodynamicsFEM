import numpy as np
from numpy import ma
import matplotlib.pyplot as plt
from matplotlib.contour import QuadContourSet
from matplotlib import axes
import scipy
import scipy.integrate
from typing import Any, Callable, Sequence

fieldType = ma.MaskedArray[tuple[int, int], np.dtype[np.float64]]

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
        if s[-1] == 0.:
            return []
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

        lines_s: Any=[curve_extract(x,spacing=sp,offset=sp/2)         for x,sp in zip(lines,spacing)]
        lines_e: Any=[curve_extract(x,spacing=sp,offset=sp/2+0.01*sp) for x,sp in zip(lines,spacing)]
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


def rolling_average(z: fieldType, n: int=4) -> fieldType:
    orig_mask = z.mask
    assert ~np.any(np.isnan(z))
    z_padded = np.pad(np.ma.filled(np.copy(z), np.nan), ((0, 0),) * (z.ndim-2) + ((n, n+1),) * 2, mode="constant", constant_values=np.nan)
    # z_padded = np.ma.masked_where(np.isnan(z_padded), z_padded)
    out = np.empty(z.shape + ((2*n+1)**2,))
    # out = np.empty(z.shape)
    # out.mask = np.tile(z.mask, reps=((2*n+1)**2,))
    # for i in range(out.shape[0]):
    #     for j in range(out.shape[1]):
    #         out[i, j] = np.nanmean(z_padded[..., i:i+2*n+1])
    for i in range(-n, n+1):
        for j in range(-n, n+1):
            curr = (i+n)*(2*n+1)+(j+n)
            if i**2 + j**2 <= n**2:
                out[..., curr] = z_padded[..., n+i:-n-1+i, n+j:-n-1+j]
            else:
                out[..., curr] = np.nan
    mean = np.nanmean(out, axis=-1)
    return np.ma.masked_where(orig_mask, mean)


def calculate_q(data):
    # BEWARE HARDCODED COEFFICIENTS!!
    kappa = 189.419
    alpha = -119968
    w0e = -817.167
    w0p = 3296.15
    ctot = 175737
    teq = 70
    A = 2.56843e-13
    G = 1.0609e-14

    x, y, T, V = data[:4]
    ue = data[(4, 5),]
    up = data[(6, 7),]
    for q, name in zip((T, V, ue, up), ("T", "V", "el", "ph")):
        print(f"{name}: {np.count_nonzero(np.isnan(np.ma.compressed(q)))}")
    qt = - kappa * np.array(np.gradient(T, 0.01))
    qv = - alpha * np.array(np.gradient(V, 0.01))
    qe = w0e * np.sqrt(ctot*teq*G) * ue
    qp = w0p * np.sqrt(ctot*teq*A) * up
    for q, name in zip((qt, qv, qe, qp), ("T", "V", "el", "ph")):
        print(f"{name}: {np.count_nonzero(np.isnan(np.ma.compressed(q)))}")
    # return qv*1e-6
    return (qt+qv+qe+qp)*1e-6


def tunnel_chamber_symmetrize(qx: fieldType, qy: fieldType) -> tuple[fieldType, ...]:
    return (qx - qx[:, ::-1])/2, (qy + qy[:, ::-1])/2


def downsample(x, y, z, dims):
    a, _, R, _ = dims
    print(f"Before: {z.shape=}")
    x = x[::2, ::2]
    y = y[::2, ::2]
    z = z[::2, ::2, ...]
    print(f"After: {z.shape=}")
    return x, y, z


def downsample_xaxis(x, z, dims):
    a, _, R, _ = dims
    xlow = np.min((x > a).nonzero()[0])
    xhigh = np.max((x < a+R/2).nonzero()[0])
    mask = np.ones(x.shape[0], dtype=bool)
    mask[xlow:xhigh] = False
    mask[xlow:xhigh:5] = True
    print(f"Before: {x.shape=}, {z.shape=}")
    x = x[mask, :]
    z = z[mask, :, ...]
    print(f"After: {x.shape=}, {z.shape=}")
    return x, z


def rectangle_integrate(x, y, qx, qy, dims=None):
    assert x.shape[1] == 1201
    psi = np.zeros_like(x)
    dx, dy = x[1, 0] - x[0, 0], y[0, 1] - y[0, 0]
    mask = qx.mask
    qx, qy = qx.filled(0), qy.filled(0)
    tmp = np.cumsum(qx, axis=1) * dy
    psi = tmp - tmp[:, 600:601] - np.cumsum(qy[:, 600:601], axis=0) * dx
    psi = np.ma.masked_array(psi, ~mask)

    return psi


def trapezoid_integrate(x, y, qx, qy, dims=None):
    assert x.shape[1] == 1201
    psi = np.zeros_like(x)
    dx, dy = x[1, 0] - x[0, 0], y[0, 1] - y[0, 0]
    mask = qx.mask
    qx, qy = qx.filled(0), qy.filled(0)
    tmp = scipy.integrate.cumulative_trapezoid(qx, dx=dy, axis=1, initial=0)
    psi = tmp - tmp[:, 600:601] - scipy.integrate.cumulative_trapezoid(qy[:, 600:601], dx=dx, axis=0, initial=0) 
    # np.cumsum(qy[:, 600:601], axis=0) * dx
    psi = np.ma.masked_array(psi, mask)

    return psi


def threepath_integrate(x, y, qx, qy, dims):
    nx, ny = x.shape
    assert ny == 1201
    a, b, R, d = dims

    mask = qx.mask
    qx_padded = np.pad(qx.filled(0), ((0, 0), (1, 1)), constant_values=0)
    qy_padded = np.pad(qy.filled(0), ((0, 0), (1, 1)), constant_values=0)
    mask_padded = np.pad(mask, ((0, 0), (1, 1)), constant_values=True)

    psi = np.ma.zeros_like(qx_padded)
    psi = np.ma.masked_where(mask_padded, psi)
    dx, dy = x[1, 0] - x[0, 0], y[0, 1] - y[0, 0]
    x_opening = np.searchsorted(x[:, 0], a, side="right")
    psi[:x_opening, 1:-1] = trapezoid_integrate(x, y, qx, qy, mask)[:x_opening, :]
    assert np.all(psi.mask == mask_padded)
    print(len(psi[:,900].mask.nonzero()[0]))

    delta = np.ma.empty((3, ny))
    
    for x in range(x_opening, nx):
        # one step right
        delta[1, :] = psi[x-1, 1:-1] - np.mean(qy_padded[x-1:x+1, 1:-1], axis=0) * dx
        qxstack = np.vstack((qx_padded[x, :-1], qx_padded[x, 1:]))
        if x == x_opening:
            print(qxstack.shape)
        qx_av = np.mean(qxstack, axis=0)
        # one step right and one down
        delta[0, :] = psi[x-1, 0:-2] - np.mean(qy_padded[x-1:x+1, 0:-2], axis=0) * dx - qx_av[:-1] * dy
        # one step right and one up
        delta[2, :] = psi[x-1, 2:] - np.mean(qy_padded[x-1:x+1, 2:], axis=0) * dx + qx_av[1:] * dy

        psi[x, 1:-1] = np.mean(delta, axis=0)
        psi[x, :] = np.ma.masked_where(mask_padded[x, :], psi[x, :])

        indices_to_correct = (psi[x].mask & ~mask_padded[x]).nonzero()[0]
        if len(indices_to_correct) == 0:
            continue

        # indices_to_correct should consist of two contiguous blocks of indices
        # want to treat each block separately
        split_ind = (indices_to_correct[1:] - indices_to_correct[:-1] > 1).nonzero()[0][0] + 1
        indices_top = indices_to_correct[split_ind:]
        bottom_ind = indices_top[0] - 1
        top_ind = indices_top[-1] + 1
        psi[x, bottom_ind:top_ind] = psi[x, bottom_ind] + scipy.integrate.cumulative_trapezoid(
            qx_padded[x, bottom_ind:top_ind], dx=dy, initial=0
        )

        indices_down = indices_to_correct[:split_ind]
        bottom_ind = indices_down[0]
        top_ind = indices_down[-1] + 1
        tmp = scipy.integrate.cumulative_trapezoid(qx_padded[x, bottom_ind:top_ind+1], dx=dy, initial=0)
        psi[x, bottom_ind:top_ind+1] = psi[x, top_ind] + tmp - tmp[-1]
        
        if x == 101:
            print("x = 101!")
            print(indices_top)
            print(indices_down)
            print("END")

    print(len(psi[:,900].mask.nonzero()[0]))
    return psi[:, 1:-1]


def fix_contours(contours: QuadContourSet, dims):
    a, _, R, d = dims
    origin = a + R - d
    paths = contours.get_paths()
    for it, path in enumerate(paths):
        x, y = np.transpose(path.vertices)
        mask = (x < a + 0.1*R) | ((x-origin)**2 + y**2 < (R - 0.2)**2)
        mask |= path.codes == 1
        mask[0] = True
        paths[it].vertices = path.vertices[mask]  # type:ignore
        paths[it].codes = path.codes[mask]  # type:ignore
        # paths[it].codes[1:] = 2  # type:ignore
        # print(np.split(path.codes, (path.codes == 1).nonzero()[0]))  # type:ignore


def add_arrowheads(contours: QuadContourSet, x, y, q, dims, arrowlength: float=0.1, angles: np.ndarray=np.array([0.]), **kwargs):
    paths = contours.get_paths()
    ax = contours.axes
    
    narrows = angles.shape[0]
    positions: ma.MaskedArray = ma.empty((len(paths), narrows, 2))
    # orientation: ma.MaskedArray = ma.empty((len(paths)*narrows, 2))
    for it, path in enumerate(paths):
        vertices: np.ndarray[np.dtype[float]] = path.vertices  # type:ignore
        nvertices: int = vertices.shape[0]
        if nvertices == 0:
            positions[it] = ma.masked
        elif np.var(vertices[:, 0]) > 0.01:
            # this is a chamber curved line
            # print("---")
            positions[it] = vertices[
                np.argmax(vertices[:, 0] * np.cos(angles)[:, np.newaxis] + vertices[:, 1] * np.sin(angles)[:, np.newaxis], axis=-1)
            ]
            # print(positions[it])
            # print(positions[it, :, 0] < 2 * dims[0])
            positions[it, positions[it, :, 0] < 2 * dims[0]] = ma.masked
            # print(positions[it])
        else:
            positions[it, 0] = vertices[np.argmin(np.abs(vertices[:,1]))]
            positions[it, 1:] = ma.masked

    positions = positions.reshape((-1, 2))
    if np.all(positions.mask):
        return

    # now get arrow orientations by interpolating the vector field q
    # x and y must have shapes (nx,), (ny,) -- these are grid points
    # q must have a shape (nx, ny, 2) -- vector field q at each point on the grid
    # arrow_pos must have a shape (narrows, 2) -- x, y coords for each arrow
    normalised_q = q/np.linalg.norm(q, axis=-1)[..., np.newaxis]
    q_int = ma.array(
        scipy.interpolate.interpn((x, y), normalised_q, positions, method="linear"),
        mask = positions.mask
    )
    colors = contours.colorizer.to_rgba(contours.cvalues)  # type:ignore
    # lw: float = contours.get_linewidth()[0] # type:ignore

    unit = "inches"

    ax.quiver(
        positions[:, 0], positions[:, 1], 
        q_int[:, 0], q_int[:, 1],
        color=colors, zorder=2, pivot="mid",
        scale=1/arrowlength, scale_units=unit,
        minlength=0.8, minshaft=0.9,
        width=arrowlength/5, units=unit, headaxislength=5, **kwargs
    )


def solenoidal_streamplot(ax: axes.Axes, data: Sequence[fieldType], dims: tuple[float, ...], integration_method: Callable[..., np.ma.MaskedArray]=trapezoid_integrate, smooth: bool | int=True, ntunnel=3, nchamber=7, line_scale: float=1, angles=np.array([np.pi, 0, -np.pi])/2, draft=False, p1=85, p2=60):
    x, y, ux, uy = data
    ux, uy = tunnel_chamber_symmetrize(ux, uy)

    if not isinstance(smooth, int):
        raise TypeError

    if (isinstance(smooth, bool) and smooth) or type(smooth) is int:
        radius = smooth if type(smooth) is int else 4  # arbitrary default
        assert type(radius) is int
        print(f"{radius=}")
        ux = rolling_average(ux, radius)
        uy = rolling_average(uy, radius)

    psi = integration_method(x, y, ux, uy, dims)

    # the levels we chose for psi depend on the presence of vortices in the chamber
    # vortices correspond to an extremum of psi in the bulk of the device,
    # i.e. on the y component of the vector field changing sign
    y0_ind = x.shape[1]//2
    ext_indices: np.ndarray = (uy[1:, y0_ind]*uy[:-1, y0_ind] < 0).nonzero()[0]
    print(ext_indices, uy.shape)
    if ext_indices.size > 0:
        ext_indices: np.ndarray = ext_indices[(ext_indices > 10) & (ext_indices < uy.shape[0] - 20)]
        # print(ext_indices)
        vortices = ext_indices.shape != (0,)
    else:
        vortices = False
    x0_ind = np.argmin(np.abs(uy[:, y0_ind]))
    a, b, R, d = dims
    x_max_ind = x.shape[0]-2
    # fix the contour spacing to make sure we have lines on the far side of the chamber
    x1_ind, x2_ind = p1*x_max_ind//100, p2*x_max_ind//100
    spacing = - psi[x1_ind, y0_ind] + psi[x2_ind, y0_ind]

    # print(vortices)
    # print(ext_indices)
    # print(psi[-10:, y0_ind])

    if vortices:
        x0_ind = ext_indices[0]
        # print(psi[x0_ind, y0_ind], psi[x1_ind, y0_ind], psi[x2_ind, y0_ind])
        # print(psi[0, y0_ind], psi[x_max_ind, y0_ind])
        # lvls_chamber = np.sort(np.linspace(psi[x0_ind, y0_ind], psi[x_max_ind, y0_ind], 2*nchamber + 1)[1::2])
        lvls_chamber = np.sort(np.arange(psi[x1_ind, y0_ind], psi[x0_ind, y0_ind], spacing))
        lvls_tunnel = np.sort(np.linspace(psi[0, y0_ind], psi[x_max_ind, y0_ind], 2*ntunnel + 1)[1::2])
    else:
        # arbitrary edge between two streamline spacing
        x0_ind = np.searchsorted(x[:, y0_ind], a, side="right")
        # lvls_chamber = np.sort(np.linspace(psi[x0_ind, y0_ind], psi[x_max_ind, y0_ind], 4*nchamber + 1))[1::2]
        lvls_chamber = np.sort(np.arange(psi[x1_ind, y0_ind], psi[x0_ind, y0_ind], spacing))
        lvls_tunnel = np.sort(np.linspace(psi[0, y0_ind], psi[x0_ind, y0_ind], 2*ntunnel + 1))[1::2]
    # print(lvls_chamber)
    # print(lvls_tunnel)
    qset = ax.contour(x + dims[0], y, psi, levels=lvls_chamber, linewidths=line_scale, colors="black", linestyles="solid", alpha=0.6)
    # add_arrowheads(qset, x[:, 0] + dims[0], y[0, :], np.stack((ux, uy), axis=-1), dims, 0.1, angles=np.array([0]))
    add_arrowheads(qset, x[:, 0] + dims[0], y[0, :], np.stack((ux, uy), axis=-1), dims, arrowlength=line_scale*0.07, angles=angles)
    qset = ax.contour(x + dims[0], y, psi, levels=lvls_tunnel, linewidths=line_scale, colors="black", linestyles="solid")
    add_arrowheads(qset, x[:, 0] + dims[0], y[0, :], np.stack((ux, uy), axis=-1), dims, arrowlength=line_scale*0.07)


def test():
    dims = (None, ) * 4
    t = np.linspace(0, 3)
    x, y = np.meshgrid(t, t)
    z = x**2 + y**2
    vec_field = np.stack((-y, x), axis=-1)
    qset = plt.contour(x, y, z, levels=np.linspace(0.5, 4, 8)**2)
    plt.contourf(x, y, z)
    add_arrowheads(qset, t, t, dims, vec_field)
    plt.colorbar()
    plt.savefig("test.png", dpi=500)
    return qset

# transparency in the chamber, full in the tunnel
if __name__ == "__main__":
    test()