"""Bounded landing experiments: unfinished ground touchdown in scheduled stance."""
import numpy as np
import mujoco as mj
from convex_mpc.leg_controller import LegController

LEGS=('FL','FR','RL','RR')
class LandingController(LegController):
    def __init__(self,model,data):
        super().__init__();self.model=model;self.data=data
        self.ground={k:False for k in LEGS};self.last_ground={k:-1. for k in LEGS}
        self.events=[]
    def update_contacts(self,feet):
        self.ground={k:False for k in LEGS}
        for ci in range(self.data.ncon):
            con=self.data.contact[ci]
            if con.efc_address<0 or abs(con.frame[2])<.7 or con.pos[2]>.03:continue
            f=np.zeros(6);mj.mj_contactForce(self.model,self.data,ci,f)
            if f[0]<=5:continue
            for k,g in feet.items():
                if g in (con.geom1,con.geom2):self.last_ground[k]=float(self.data.time)
        for k in LEGS:self.ground[k]=self.data.time-self.last_ground[k]<.02
    def pending(self,leg,gait):
        target=getattr(self,f'{leg}_td_pos',None)
        return bool(gait.descending and target is not None and target[2]<.05 and target[0]>gait.bounds()[1] and not self.ground[leg])
    def compute_leg_torque(self,leg,go2,gait,contact_force,current_time):
        out=super().compute_leg_torque(leg,go2,gait,contact_force,current_time)
        index=LEGS.index(leg)
        if gait.compute_current_mask(current_time).ravel()[index] and self.pending(leg,gait):
            target=getattr(self,f'{leg}_td_pos').copy()
            pos,vel=go2.get_single_foot_state_in_world(leg)
            # Keep seeking the planned touchdown instead of applying a stance
            # ground-reaction torque to a foot with no ground contact.
            force=200.*(target-pos)-20.*vel
            g,C,_=go2.compute_dynamcis_terms()
            sl=slice(6+3*index,9+3*index)
            out.tau=go2.compute_3x3_foot_Jacobian_world(leg).T@force+(C@go2.current_config.get_dq()+g)[sl]
            out.pos_des=target;out.vel_des=np.zeros(3)
            self.events.append(dict(time=current_time,leg=leg,event='late_touchdown_hold',position=pos.tolist(),target=target.tolist()))
        return out
