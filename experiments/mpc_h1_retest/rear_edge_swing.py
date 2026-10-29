"""Known-edge rear swing: transfer horizontally before lowering."""
import numpy as np

def delayed_drop(start, target, duration):
    mid=np.array(target).copy();mid[2]=max(start[2],target[2])+.04
    points=[np.array(start).copy(),mid,np.array(target).copy()]
    def trajectory(time):
        segment=0 if time<.6*duration else 1
        span=(.6 if segment==0 else .4)*duration
        local=time if segment==0 else time-.6*duration
        u=float(np.clip(local/span,0,1));delta=points[segment+1]-points[segment]
        h=10*u**3-15*u**4+6*u**5
        dh=(30*u**2-60*u**3+30*u**4)/span
        ddh=(60*u-180*u**2+120*u**3)/span**2
        return points[segment]+delta*h,delta*dh,delta*ddh
    return trajectory
