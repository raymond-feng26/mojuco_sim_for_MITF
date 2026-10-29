"""Known-geometry straight ground/block/platform adapter; no on-block turn."""
import numpy as np
from convex_mpc.gait import Gait
from terrain_gait import TerrainGait,smooth

class PlatformGait(TerrainGait):
    def platform_bounds(self):
        g=self.model.geom('test_platform_geom').id
        c=self.data.geom_xpos[g];s=self.model.geom_size[g]
        return c[0]-s[0],c[0]+s[0],c[1]-s[1],c[1]+s[1],c[2]+s[2]
    def target(self,p):
        p=np.array(p,dtype=float).copy()
        front,rear,cy,top=self.bounds();edge,end,left,right,height=self.platform_bounds()
        if left+.04<p[1]<right-.04 and edge-.12<p[0]<edge+.06:p[0]=edge+.06
        if edge<=p[0]<=end and left<=p[1]<=right:
            p[2]=height+.022
        else:
            if abs(p[1]-cy)<.26 and front-.12<p[0]<front+.06:p[0]=front+.06
            p[2]=top+.022 if front<=p[0]<=rear and abs(p[1]-cy)<.3 else .02
        return p
    def compute_swing_traj_and_touchdown(self,go2,leg):
        _,raw=self.raw_swing_plan(go2,leg)
        pf=self.target(raw);p0=go2.get_single_foot_state_in_world(leg)[0].copy()
        bump=.1
        if max(p0[2],pf[2])>.05:
            bump=max(.1,max(p0[2],pf[2])+.05-(p0[2]+pf[2])/2)
        fn=self.make_swing_trajectory(p0,pf,self.swing_time,bump)
        self.plans.append(dict(time=float(self.data.time),leg=leg,start=p0.tolist(),target=pf.tolist(),bump=bump))
        return fn,pf
    def body_height(self,x):
        front,_,_,top=self.bounds();edge,_,_,_,height=self.platform_bounds()
        return .27+top*smooth((x-(front-.50))/.60)+(height-top)*smooth((x-(edge-.50))/.60)
    def body_pitch(self,x):
        front,_,_,_=self.bounds();edge,_,_,_,_=self.platform_bounds()
        return -.25*sum(smooth((x-(e-.25))/.2)-smooth((x-(e+.15))/.2) for e in (front,edge))
