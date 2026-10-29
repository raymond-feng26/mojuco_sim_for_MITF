"""Development variants; original TerrainGait remains unchanged."""
import numpy as np
import mujoco as mj
from terrain_gait import TerrainGait

class DescentGait(TerrainGait):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.levels={k:0. for k in ('FL','FR','RL','RR')}
        self.descending=False;self.reference_log=[]
        self.zref=.27;self.pref=0.
    def update_support(self,feet):
        _,rear,_,top=self.bounds()
        for k,g in feet.items():
            for ci in range(self.data.ncon):
                con=self.data.contact[ci]
                if g not in (con.geom1,con.geom2) or con.efc_address<0:continue
                f=np.zeros(6);mj.mj_contactForce(self.model,self.data,ci,f)
                if f[0]>5 and abs(float(con.frame[2]))>.7:
                    self.levels[k]=float(np.clip(con.pos[2],0,top))
        x=float(self.data.qpos[0])
        if not self.descending:
            self.zref=super().body_height(x);self.pref=super().body_pitch(x)
            if x>rear-.35 and any(self.levels[k]<.03 and self.data.geom_xpos[feet[k],0]>rear for k in ('FL','FR')):
                self.descending=True
        if self.descending:
            front=(self.levels['FL']+self.levels['FR'])/2
            back=(self.levels['RL']+self.levels['RR'])/2
            target_z=.27+(front+back)/2
            target_pitch=float(np.clip(np.arctan2(back-front,.4),-.3,.3))
            self.zref+=float(np.clip(target_z-self.zref,-.25*.005,.25*.005))
            self.pref+=float(np.clip(target_pitch-self.pref,-1.*.005,1.*.005))
        self.reference_log.append(dict(time=float(self.data.time),descending=self.descending,zref=self.zref,pitchref=self.pref,levels=self.levels.copy()))
    def body_height(self,x):return self.zref if self.descending else super().body_height(x)
    def body_pitch(self,x):return self.pref if self.descending else super().body_pitch(x)
    def compute_swing_traj_and_touchdown(self,go2,leg):
        fn,pf=super().compute_swing_traj_and_touchdown(go2,leg)
        endpoint=fn(self.swing_time)[0]
        # Parent may return an unchanged flat swing but a snapped touchdown.
        # Make the executed trajectory agree with its declared target.
        if not np.allclose(endpoint,pf,rtol=0,atol=1e-10):
            p0=go2.get_single_foot_state_in_world(leg)[0].copy()
            fn=self.make_swing_trajectory(p0,pf,self.swing_time,.1)
        self.plans[-1]['executed_endpoint']=fn(self.swing_time)[0].tolist()
        self.plans[-1]['endpoint_corrected']=bool(np.max(np.abs(endpoint-pf))>1e-10)
        return fn,pf
