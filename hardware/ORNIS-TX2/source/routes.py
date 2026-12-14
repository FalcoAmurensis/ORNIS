"""Example service paths. Coordinates in enclosure frame. All values in mm.
The nominal diameters of the leads and the boot lengths must be checked on the actual hardware.
"""
import math
import numpy as np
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
    dc.extend([(107,85,33),(107,91,33)])
    result=[np.array(dc)]
    for index in range(2):
        if index==0:
            x,y,r,top,lead,r2,dest=106.,-64.5125,18.,56.,55.5,26.,-58.
        else:
            x,y,r,top,lead,r2,dest=103.,-48.0125,15.,49.,50.,22.,42.
        z=36.0704
        p=[(103,y,z)]
        if index==0:p.append((x,y,z))
        for t in frac(1):
            a=t*math.pi/2
            p.append((x+r*math.sin(a),y+r*(1-math.cos(a)),z))
        X=x+r
        for t in frac(3):p.append((X,y+r+(lead-y-r)*t,z+(top-z)*smooth(t)))
        for t in frac(1):
            a=t*math.pi/2
            p.append((X-r2*(1-math.cos(a)),lead+r2*math.sin(a),top))
        Y=lead+r2
        r3=16.
        if index==0:
            p.append((30,Y,top))
            for t in frac(2):p.append((30-58*t,Y,top+(35-top)*smooth(t)))
            p.append((dest+r3,Y,35))
            zf=35.
        else:
            zf=43.
            for t in frac(1):p.append((X-r2+(dest+r3-(X-r2))*t,Y,top+(zf-top)*smooth(t)))
        for t in frac(1):
            a=t*math.pi/2
            p.append((dest+r3-r3*math.sin(a),Y+r3*(1-math.cos(a)),zf))
        if index==1:
            # S-shaped tangent transition leaves the rear crimp termination straight.
            rz0=zf-35.
            dy0=108.0-88.
            radius=(dy0*dy0+rz0*rz0)/(4*rz0)
            angle=2*math.atan2(rz0,dy0)
            for t in frac(1):
                p.append((dest,88+radius*math.sin(t*angle),zf-radius*(1-math.cos(t*angle))))
            for t in frac(1):
                p.append((dest,88+dy0-radius*math.sin((1-t)*angle),35+radius*(1-math.cos((1-t)*angle))))
        p.append((dest,119,35))
        result.append(np.array(p))
    return result

