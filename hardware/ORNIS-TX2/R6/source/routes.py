# Dimensioned exemplar only. TX2 launch points inferred from TTP opening.
# The first five mm and the exact slack loop need the real connectors.

import math
import numpy as np
from scipy.interpolate import CubicSpline
A_Y=-64.
A_Z=55.
B_X=5.
B_Z=64.
def rf_geometry(k):
    if k==0:
        return [[-34.5,35.9,36.65],[-43.,35.9,36.75],[-55,33,38],[-61,23,40.8],[-61.5,6,43.0],[-66,-9,47.5],[-83,-17,52],[-93,-26,55],[-95.05,-37,55]],[-95.05,A_Y+4.5,A_Z]
    return [[-34.5,41.55,36.65],[-43,41.6,36.85],[-52,46.5,39],[-54,57,43.5],[-47,69,46.8],[-25,74,45],[-6,76,42.2],[3,83,41],[B_X,93,41.8],[B_X,101.0,45.8],[B_X,104.05,53]], [B_X,104.05,B_Z-4.5]
def rf_curve(i,n):
    p,last=rf_geometry(i)
    p=np.asarray(p);t=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    lead=last-p[-1];lead=lead/np.linalg.norm(lead)
    s=CubicSpline(t,p,bc_type=((1,[-1.,0.,0.]),(1,lead)))
    return np.vstack([s(np.linspace(0,t[-1],8*n+1)),last])

def paths(n=12):
    def frac(k):return (j/(k*n) for j in range(1,k*n+1))
    def smooth(t):return (3-2*t)*t*t
    # The tail is tangent to the power connector. The rear offset uses two tangent arcs.
    x0,y0,z0=109.15,-77.1625,31.1704
    r=21.5;x=x0+r
    dc=[(x0,y0,z0)]
    for t in frac(1):
        a=math.pi*t/2
        dc.append((x0+r*math.sin(a),y0+r*(1-math.cos(a)),z0))
    for t in frac(2):dc.append((x,y0+r+(30-y0-r)*t,z0+(33-z0)*smooth(t)))
    dx=x-107;dy=48
    r=(dx**2+dy**2)/(4*dx)
    bend=2*math.atan2(dx,dy)
    for t in frac(1):
        a=t*bend
        dc.append((x-r*(1-math.cos(a)),30+r*math.sin(a),33))
    for t in frac(1):
        a=(1-t)*bend
        dc.append((107+r*(1-math.cos(a)),78-r*math.sin(a),33))
    dc.extend([(107,85,33),(107,91,33),(107,100,33)])
    return [np.array(dc),rf_curve(0,n),rf_curve(1,n)]
