import numpy as np
import matplotlib
import matplotlib.pyplot as pl
import matplotlib.gridspec as gridspec
import csv
import matplotlib.colors as colors
matplotlib.rcParams.update({'font.size': 12})

#rc('text', usetex=True)
#matplotlib.rcParams['text.latex.preamble'] = [
#       r'\usepackage{siunitx}',   # i need upright \micro symbols, but you need...
#       r'\sisetup{detect-all}',   # ...this to force siunitx to actually use your fonts
#       r'\usepackage{helvet}',    # set the normal font here
#       r'\usepackage{sansmath}',  # load up the sansmath so that math -> helvet
#       r'\sansmath'               # <- tricky! -- gotta actually tell tex to use!
#] 

def streamQuiver(ax,sp,*args,spacing=None,n=5,**kwargs):
    """ Plot arrows from streamplot data  
    The number of arrows per streamline is controlled either by `spacing` or by `n`.
    See `lines_to_arrows`.
    """
    def curve_coord(line=None):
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
            spacing = [ curve_coord(line)[-1]/n for line in lines]
        try:
            len(spacing)
        except:
            spacing=[spacing]*len(lines)

        lines_s=[curve_extract(line,spacing=sp,offset=sp/2)         for line,sp in zip(lines,spacing)]
        lines_e=[curve_extract(line,spacing=sp,offset=sp/2+0.01*sp) for line,sp in zip(lines,spacing)]
        arrow_x  = [line[i,0] for line in lines_s for i in range(len(line))]
        arrow_y  = [line[i,1] for line in lines_s for i in range(len(line))]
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


def shiftedColorMap(cmap, start=0, midpoint=0.5, stop=1.0, name='shiftedcmap'):
    '''
    Function to offset the "center" of a colormap. Useful for
    data with a negative min and positive max and you want the
    middle of the colormap's dynamic range to be at zero.

    Input
    -----
      cmap : The matplotlib colormap to be altered
      start : Offset from lowest point in the colormap's range.
          Defaults to 0.0 (no lower offset). Should be between
          0.0 and `midpoint`.
      midpoint : The new center of the colormap. Defaults to 
          0.5 (no shift). Should be between 0.0 and 1.0. In
          general, this should be  1 - vmax / (vmax + abs(vmin))
          For example if your data range from -15.0 to +5.0 and
          you want the center of the colormap at 0.0, `midpoint`
          should be set to  1 - 5/(5 + 15)) or 0.75
      stop : Offset from highest point in the colormap's range.
          Defaults to 1.0 (no upper offset). Should be between
          `midpoint` and 1.0.
    '''
    cdict = {
        'red': [],
        'green': [],
        'blue': [],
        'alpha': []
    }

    # regular index to compute the colors
    reg_index = np.linspace(start, stop, 257)

    # shifted index to match the data
    shift_index = np.hstack([
        np.linspace(0.0, midpoint, 128, endpoint=False), 
        np.linspace(midpoint, 1.0, 129, endpoint=True)
    ])

    for ri, si in zip(reg_index, shift_index):
        r, g, b, a = cmap(ri)

        cdict['red'].append((si, r, r))
        cdict['green'].append((si, g, g))
        cdict['blue'].append((si, b, b))
        cdict['alpha'].append((si, a, a))

    newcmap = matplotlib.colors.LinearSegmentedColormap(name, cdict)
    pl.register_cmap(cmap=newcmap)

    return newcmap
    
    
    
c_yellow=np.array([255/255., 213/255., 79/255.,1.])
c_red=np.array([244./255., 81./255., 30./255.,1.0])
c_blue=np.array([51./255., 0./255., 153./255.,1.0])
c_azur=np.array([2./255., 136./255., 209./255.,1.0])

c_black=np.array([0./255., 0./255., 0./255.,1.0])
c_green=np.array([96./255., 172./255., 63./255.,1.0])
c_blue=np.array([26./255., 97./255., 191./255.,1.0])
c_red=np.array([206./255., 30./255., 65./255.,1.0])
c_cyan=np.array([30./255., 165./255., 180./255.,1.0])



# Create 2 subplots, one above the other
gs = gridspec.GridSpec(2, 1)
# Plot the streamlines with an appropriate colormap and arrow style

x=[]
y=[]
T_viscous=[]
Q_Drift_x=[]
Q_Drift_y=[]
Q_delta_x=[]
Q_delta_y=[]
T_Fourier=[]
Q_Fourier_x=[]
Q_Fourier_y=[]
with open('stream.csv', 'r') as csvfile:
    reader = csv.reader(csvfile, delimiter=',')
    for row in reader:
        if 'Indeterminate' not in row:
            x+=[float(row[0])]
            y+=[float(row[1])]
            T_viscous+=[float(row[2])]
            Q_Drift_x+=[float(row[3])]
            Q_Drift_y+=[float(row[4])]
            Q_delta_x+=[float(row[5])]
            Q_delta_y+=[float(row[6])]
            T_Fourier+=[float(row[7])]
            Q_Fourier_x+=[float(row[8])]
            Q_Fourier_y+=[float(row[9])]
        else:
            x+=[float(row[0])]
            y+=[float(row[1])]
            T_viscous+=[float('nan')]
            Q_Drift_x+=[float('nan')]
            Q_Drift_y+=[float('nan')]
            Q_delta_x+=[float('nan')]
            Q_delta_y+=[float('nan')]
            T_Fourier+=[float('nan')]
            Q_Fourier_x+=[float('nan')]
            Q_Fourier_y+=[float('nan')]
            

min_x=np.amin(x)
max_x=np.amax(x)

min_y=np.amin(y)
max_y=np.amax(y)

print(min_x, max_x, min_y, max_y)

delta_x=0.05
delta_y=delta_x
array_x=np.arange(min_x,max_x+delta_x,delta_x)
array_y=np.arange(min_y,max_y+delta_y,delta_y)

Xgrid, Ygrid = np.meshgrid(array_x, array_y, sparse=False, indexing='xy')
Q_Drift_x_arr=np.zeros_like(Xgrid)
Q_Drift_y_arr=np.zeros_like(Xgrid)
Q_delta_x_arr=np.zeros_like(Xgrid)
Q_delta_y_arr=np.zeros_like(Xgrid)
Q_Fourier_x_arr=np.zeros_like(Xgrid)
Q_Fourier_y_arr=np.zeros_like(Xgrid)
T_viscous_arr=np.zeros_like(Xgrid)
T_Fourier_arr=np.zeros_like(Xgrid)

Q_arr_chamber=np.zeros_like(Xgrid)
Q_Fourier_arr_chamber=np.zeros_like(Xgrid)
Q_arr_tunnel=np.zeros_like(Xgrid)
Q_Fourier_arr_tunnel=np.zeros_like(Xgrid)

R = 6
a = .5
b = 2.5
shift = a + R - .01
Tavvisc=0.
TFav=0.
prefact=4

TmaxFour=0.
TminFour=1000.

TmaxVisc=0.
TminVisc=1000.
n_av=0.
idx=0
for j in range(0,int(Xgrid.shape[1])):
    for i in range(0,int(Xgrid.shape[0])):
        if (Xgrid[i,j]>=-a and Xgrid[i,j]<=a and Ygrid[i,j]>=-b and Ygrid[i,j]<=b) or (((Xgrid[i,j] - shift)**2 + Ygrid[i,j]**2)**0.5<=R):
            Q_Drift_x_arr[i,j]=Q_Drift_x[idx]
            Q_Drift_y_arr[i,j]=Q_Drift_y[idx]
            Q_delta_x_arr[i,j]=Q_delta_x[idx]
            Q_delta_y_arr[i,j]=Q_delta_y[idx]
            Q_Fourier_x_arr[i,j]=Q_Fourier_x[idx]
            Q_Fourier_y_arr[i,j]=Q_Fourier_y[idx]
            T_viscous_arr[i,j]=T_viscous[idx]
            T_Fourier_arr[i,j]=T_Fourier[idx]
            if Xgrid[i,j]>=2.1:
                Tavvisc+=T_viscous[idx]
                TFav+=T_Fourier[idx]
                n_av+=1
                if T_viscous[idx]> TmaxVisc:
                    TmaxVisc=T_viscous[idx]
                if T_viscous[idx]< TminVisc:
                    TminVisc=T_viscous[idx]
                if T_Fourier[idx]> TmaxVisc:
                    TmaxFour=T_Fourier[idx]
                if T_Fourier[idx]< TminVisc:
                    TminFour=T_Fourier[idx]
        else:
            Q_Drift_x_arr[i,j]=float('nan')
            Q_Drift_y_arr[i,j]=float('nan')
            Q_delta_x_arr[i,j]=float('nan')
            Q_delta_y_arr[i,j]=float('nan')
            Q_Fourier_x_arr[i,j]=float('nan')
            Q_Fourier_y_arr[i,j]=float('nan')
            T_viscous_arr[i,j]=float('nan')
            T_Fourier_arr[i,j]=float('nan')
        idx+=1
Tavvisc=Tavvisc/n_av
TFav=TFav/n_av
print(Tavvisc, TmaxVisc-Tavvisc,Tavvisc-TminVisc)
print(TFav,TmaxFour-TFav,TFav-TminFour )

for j in range(0,int(Xgrid.shape[1])):
    for i in range(0,int(Xgrid.shape[0])):
        if (Xgrid[i,j]>=-a and Xgrid[i,j]<=a and Ygrid[i,j]>=-b and Ygrid[i,j]<=b):
            Q_arr_chamber[i,j]=float('nan')
            Q_Fourier_arr_chamber[i,j]=float('nan')
            Q_arr_tunnel[i,j]=np.sqrt((Q_Drift_x_arr[i,j]+Q_delta_x_arr[i,j])**2+(Q_Drift_y_arr[i,j]+Q_delta_y_arr[i,j])**2)
            Q_Fourier_arr_tunnel[i,j]=np.sqrt((Q_Fourier_x_arr[i,j])**2+(Q_Fourier_y_arr[i,j])**2)
        elif (((Xgrid[i,j] - shift)**2 + Ygrid[i,j]**2)**0.5<=R) and Xgrid[i,j]>=a+1:
            Q_arr_chamber[i,j]=np.sqrt((Q_Drift_x_arr[i,j]+Q_delta_x_arr[i,j])**2+(Q_Drift_y_arr[i,j]+Q_delta_y_arr[i,j])**2)
            Q_Fourier_arr_chamber[i,j]=np.sqrt((Q_Fourier_x_arr[i,j])**2+(Q_Fourier_y_arr[i,j])**2)
            Q_arr_tunnel[i,j]=float('nan')
            Q_Fourier_arr_tunnel[i,j]=float('nan')
        else:
            Q_arr_chamber[i,j]=float('nan')
            Q_Fourier_arr_chamber[i,j]=float('nan')
            Q_arr_tunnel[i,j]=float('nan')
            Q_Fourier_arr_tunnel[i,j]=float('nan')



def _forward_q(x):
    return 100*np.sqrt(x)


def _inverse_q(x):
    return x*x/10000
    

cvals_q = [0,0.00005,0.00012,0.0002,0.0003,0.0004,0.00045,0.0005,0.0006,0.0115,0.0224,0.034]
color_list_q = ["black","indigo","blue","cyan","green","lime","yellow","orange","red","firebrick","maroon","saddlebrown"]
norm_q = colors.FuncNorm((_forward_q, _inverse_q), vmin=0,vmax=0.034)
tuples_q = list(zip(map(norm_q,cvals_q), color_list_q))
my_colmap_q = matplotlib.colors.LinearSegmentedColormap.from_list("my_q",tuples_q,N=1000000)
my_colmap_q.set_bad(color='white')


################################################################
#					START PLOTTING
################################################################
fig, axs = pl.subplots(2,1)


def _forward(x):
    return np.arctan(x)+np.pi/2


def _inverse(x):
    return np.tan(x-np.pi/2)

avT=Tavvisc
print(avT)
delta=0.02 #185572175415345
delta_T_all=12.5
ideal_avT=60.0
ax = axs[0] # row 0, col 0
cvals  = [ideal_avT-delta_T_all,avT-(delta_T_all/12.5)*5.,avT-prefact*delta,avT-delta,avT+delta,avT+prefact*delta,avT+(delta_T_all/12.5)*5.,ideal_avT+delta_T_all]

c_cyan_1='#006bcf' #'#006bb3'
c_orange_1='#e65727'
color_list = ["midnightblue",c_blue,c_cyan_1,c_cyan,"orange",c_orange_1,c_red,"maroon"]

norm=colors.FuncNorm((_forward, _inverse), vmin=ideal_avT-delta_T_all,vmax=ideal_avT+delta_T_all)
tuples = list(zip(map(norm,cvals), color_list))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("my",tuples,N=1000000)

plc = ax.contourf(Xgrid, Ygrid, T_viscous_arr, 10000,cmap=cmap,norm=norm)
for c in plc.collections:
    c.set_edgecolor("face")
    
col_arr = np.sqrt((Q_Drift_x_arr+Q_delta_x_arr)**2+(Q_Drift_y_arr+Q_delta_y_arr)**2)
    
sp=ax.streamplot(Xgrid, Ygrid, Q_Drift_x_arr+Q_delta_x_arr, Q_Drift_y_arr+Q_delta_y_arr, color='black', norm = norm_q, linewidth=1.,
              density=0.8, arrowstyle='-', arrowsize=1.,zorder=1)
qv = streamQuiver(ax,sp,spacing=.75, scale=35, color='black', headwidth=25, headlength=40, headaxislength=40)

#ax.set_title('Viscous temperature profile',fontsize=20)

ax.set_xlabel(r'$x$ $(\mu {\rm m})$',fontsize=20,labelpad=-1)
ax.set_ylabel(r'$y$ $(\mu {\rm m})$',fontsize=20,labelpad=5)
ax.set_aspect('equal')
ax.tick_params(axis='both', which='both', direction='in',pad=5, labelsize=20)
ax.tick_params(axis='both', which='both', direction='in',pad=5, labelsize=20)
ax.set_yticks(np.arange(-8,8.01,1),minor=True)
ax.set_xticks(np.arange(0,15.01,2),minor=False)
ax.set_xticks(np.arange(0,15.01,1),minor=True)
#ax.scatter([3],[3.5],c="white",zorder=10,marker='x',linewidths=2)
#ax.scatter([3],[-3.5],c="white",zorder=10)

ax.text(-1.3*1.5,4.5*1.5,r'$\mathbf{ a)}$', fontsize=20)
ax.text(8.5*1.5,2.,r'$T\;\left({\rm K}\right)$', fontsize=20)

ax.set_ylim([-R,R])
ax.set_xlim([-a,shift+R])
point_x=2.75
point_y=3.9
circle1=pl.Circle((point_x,point_y),.5, alpha=.5, color='black')
circle2=pl.Circle((point_x,-point_y),.5, alpha=.5, color='black')
ax.add_patch(circle1)
ax.add_patch(circle2)
################################################################

ax = axs[1] # row 0, col 0

avT=TFav
print(avT)
delta=0.02 #185572175415345
delta_T_all=12.5
ideal_avT=60.0
norm=colors.FuncNorm((_forward, _inverse), vmin=ideal_avT-delta_T_all,vmax=ideal_avT+delta_T_all)

cvals  = [ideal_avT-delta_T_all,avT-(delta_T_all/12.5)*5.,avT-prefact*delta,avT-delta,avT+delta,avT+prefact*delta,avT+(delta_T_all/12.5)*5.,ideal_avT+delta_T_all]

tuples = list(zip(map(norm,cvals), color_list))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("my",tuples,N=1000000)

plc = ax.contourf(Xgrid, Ygrid, T_Fourier_arr, 10000,cmap=cmap,norm=norm)
for c in plc.collections:
    c.set_edgecolor("face")
    
sp=ax.streamplot(Xgrid, Ygrid,Q_Fourier_x_arr, Q_Fourier_y_arr, color='black', linewidth=1.,
              density=0.8, arrowstyle='-', arrowsize=1.,zorder=1)
qv = streamQuiver(ax,sp,spacing=.75, scale=35, color='black', headwidth=25, headlength=40, headaxislength=40)

#ax.set_title('Fourier\'s temperature profile',fontsize=20)

ax.set_xlabel(r'$x$ $(\mu {\rm m})$',fontsize=20,labelpad=-1)
ax.set_ylabel(r'$y$ $(\mu {\rm m})$',fontsize=20,labelpad=5)
ax.set_aspect('equal')
ax.tick_params(axis='both', which='both', direction='in',pad=5,labelsize=20)
ax.set_yticks(np.arange(0,9.01,1),minor=True)
ax.set_xticks(np.arange(0,15.01,2),minor=False)
point_x=2.75
point_y=3.9
circle1=pl.Circle((point_x,point_y),.5, alpha=.5, color='black')
circle2=pl.Circle((point_x,-point_y),.5, alpha=.5, color='black')
ax.add_patch(circle1)
ax.add_patch(circle2)
#ax.scatter([3],[3.5],c="white",zorder=10,marker='x',linewidths=2)
#ax.scatter([3],[-3.5],c="white",zorder=10)
ax.set_yticks(np.arange(-8,8.01,1),minor=True)
ax.set_xticks(np.arange(0,15.01,2),minor=False)
ax.set_xticks(np.arange(0,15.01,1),minor=True)
ax.text(-1.3*1.5,4.5*1.5,r'$\mathbf{ b)}$', fontsize=20)
#ax.text(9.3*1.5,5.9*1.5,r'$T\;\left({\rm K}\right)$', fontsize=20)

ax.set_ylim([-R,R])
ax.set_xlim([-a,shift+R])


fig.subplots_adjust(right=2)
cbar_ax = fig.add_axes([1.25, 0.25, 0.015, 0.5])
cbar=fig.colorbar(plc, cax=cbar_ax, ticks=np.arange(30,90,5))
cbar.ax.tick_params(labelsize=20)


norm_h=colors.FuncNorm((_forward, _inverse), vmin=ideal_avT-5*delta,vmax=ideal_avT+5*delta)
#colors_cut = cmap(np.linspace((np.arctan(69.7-70)+np.pi/2)/np.pi,(np.arctan(70.3-70)+np.pi/2)/np.pi, cmap.N))
colors_cut = cmap(np.linspace(norm(ideal_avT-5*delta),norm(ideal_avT+5*delta), cmap.N))
cmap_cut = matplotlib.colors.LinearSegmentedColormap.from_list('cut', colors_cut)
cbar_ax2 = fig.add_axes([1.31, 0.35, 0.015, 0.3])
cbar2 = matplotlib.colorbar.ColorbarBase(cbar_ax2,cmap=cmap_cut,ticks=norm_h([ideal_avT-5*delta,ideal_avT,ideal_avT+5*delta]))
cbar2.ax.tick_params(labelsize=20)
cbar2.set_ticklabels([ideal_avT-5*delta,ideal_avT,ideal_avT+5*delta])




fig.set_size_inches(18, 16)
fig.savefig('temp_flux.png', dpi=200, bbox_inches="tight", transparent=True)
