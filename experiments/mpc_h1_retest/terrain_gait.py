"""Known-geometry footholds for the isolated test block, not learned perception.

Uses measured block pose from MuJoCo. Upstream MPC consumes these same footholds.
"""
import numpy as np
from convex_mpc.gait import Gait

def smooth(u):
    u=float(np.clip(u,0,1));return u*u*(3-2*u)

class TerrainGait(Gait):
    def __init__(self,model,data,height,frequency=3.):
        super().__init__(frequency,.6)
        self.model,self.data,self.height=model,data,height
        self.block=model.body('test_block').id
        self.plans=[]
    def bounds(self):
        center=self.data.xpos[self.block]
        return center[0]-.3,center[0]+.3,center[1],center[2]+self.height/2
    def target(self,p):
        p=np.array(p,dtype=float).copy();front,rear,cy,top=self.bounds()
        if abs(p[1]-cy)<.26:
            if front-.12<p[0]<front+.06:p[0]=front+.06
            if rear-.04<p[0]<rear+.12:p[0]=rear+.12
            p[2]=top+.022 if front<=p[0]<=rear else .02
        else:p[2]=.02
        return p
    def compute_touchdown_world_for_traj_purpose_only(self,go2,leg):
        if getattr(self,'world_prediction_velocity',False):
            from prediction_velocity import touchdown_world
            return self.target(touchdown_world(self,go2,leg))
        return self.target(super().compute_touchdown_world_for_traj_purpose_only(go2,leg))
    def compute_swing_traj_and_touchdown(self,go2,leg):
        base_fn,pf=self.raw_swing_plan(go2,leg)
        pf=self.target(pf);p0=go2.get_single_foot_state_in_world(leg)[0].copy()
        front,rear,cy,top=self.bounds()
        crosses=(min(p0[0],pf[0])<rear and max(p0[0],pf[0])>front and abs(pf[1]-cy)<.3)
        apex=max(p0[2],pf[2],top+.022 if crosses else .022)+.05
        bump=apex-(p0[2]+pf[2])/2
        fn=self.make_swing_trajectory(p0,pf,self.swing_time,max(.1,bump)) if crosses else base_fn
        self.plans.append(dict(time=float(self.data.time),leg=leg,start=p0.tolist(),target=pf.tolist(),apex=apex))
        return fn,pf
    def raw_swing_plan(self,go2,leg):
        if getattr(self,'body_frame_foot_feedback',False):
            from foot_feedback import swing_plan
            return swing_plan(self,go2,leg)
        return Gait.compute_swing_traj_and_touchdown(self,go2,leg)
    def body_height(self,x):
        front,rear,_,top=self.bounds()
        return .27+top*smooth((x-(front-.50))/.60)*(1-smooth((x-(rear-.15))/.55))
    def body_pitch(self,x):
        front,rear,_,_=self.bounds()
        climb=smooth((x-(front-.25))/.2)-smooth((x-(front+.15))/.2)
        descend=smooth((x-(rear-.2))/.2)-smooth((x-(rear+.2))/.2)
        return -.25*climb+.25*descend
