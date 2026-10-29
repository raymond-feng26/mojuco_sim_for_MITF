"""Bounded P1 descent and ground staging; route coordinates rigidly transformed."""
import numpy as np
import mujoco as mj
from platform_turn import PlatformTurn,wrap
from platform_gait import PlatformGait

class Approach(PlatformTurn):
    def __init__(self):
        super().__init__();self.departed=False;self.index=0;self.hold=None
        self.targets=[(1.95,0.),(.45,0.),(.45,.8),(-.4,.8)]
    def command(self,data,ready,speed,dt):
        if not self.departed:
            cmd=super().command(data,ready,speed,dt)
            if self.done:
                self.done=False;self.departed=True;self.phase='centerline';self.stage_time=float(data.time)
                self.cv=np.array(cmd,dtype=float)
            return cmd
        t=float(data.time);w,x,y,z=data.qpos[3:7]
        yaw=float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
        phase_names=['centerline','descend','west_runup','south_runup','ground_align']
        target=np.array(self.targets[min(self.index,3)])
        error=target-data.qpos[:2]
        desired_yaw=-np.pi if self.index<4 else -np.pi/2
        if getattr(self,'reverse_first_descent',False) and self.index<4:desired_yaw=0.
        velocity=np.clip(1.2*error,-.4,.4)
        if self.index==1:velocity[1]=np.clip(velocity[1],-.08,.08)
        c,s=np.cos(yaw),np.sin(yaw)
        cmd=np.array([c*velocity[0]+s*velocity[1],-s*velocity[0]+c*velocity[1],np.clip(1.5*wrap(desired_yaw-yaw),-.6,.6)])
        reached=np.linalg.norm(error)<.055
        # Ground staging cannot complete while still supported by elevated terrain.
        if self.index>=1:reached=reached and self.ground_supported
        if self.index==4:reached=reached and abs(wrap(desired_yaw-yaw))<np.deg2rad(5)
        if reached:
            if self.hold is None:self.hold=t
            if t-self.hold>=.4:
                self.events.append(dict(event=phase_names[self.index]+'_complete',time=t,position=data.qpos[:3].tolist(),yaw=yaw))
                self.index+=1;self.hold=None;self.stage_time=t
                if self.index==5:self.done=True;self.phase='complete'
        else:self.hold=None
        if not self.done:self.phase=phase_names[self.index]
        if t-self.stage_time>12:self.failure=self.phase+'_timeout'
        self.cv+=np.clip(cmd-self.cv,-np.array([1.,.4,.8])*dt,np.array([1.,.4,.8])*dt)
        self.log.append(dict(time=t,phase=self.phase,yaw=yaw,command=self.cv.tolist()))
        return tuple(self.cv)

class ApproachGait(PlatformGait):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.departed=False
        self.levels={k:.3 for k in ('FL','FR','RL','RR')};self.zref=.57;self.pref=0.;self.reference_log=[]
    def update_support(self,feet):
        for k,g in feet.items():
            for i in range(self.data.ncon):
                con=self.data.contact[i]
                if g not in (con.geom1,con.geom2) or con.efc_address<0:continue
                f=np.zeros(6);mj.mj_contactForce(self.model,self.data,i,f)
                if f[0]>5 and abs(float(con.frame[2]))>.7:self.levels[k]=float(np.clip(con.pos[2],0,.3))
        if self.departed:
            front=(self.levels['FL']+self.levels['FR'])/2;back=(self.levels['RL']+self.levels['RR'])/2
            self.zref+=float(np.clip(.27+(front+back)/2-self.zref,-.25*.005,.25*.005))
            self.pref+=float(np.clip(np.clip(np.arctan2(back-front,.4),-.3,.3)-self.pref,-.005,.005))
            self.reference_log.append(dict(time=float(self.data.time),zref=self.zref,pitchref=self.pref,levels=self.levels.copy()))
    def target(self,p):
        if not self.departed:return super().target(p)
        p=np.array(p,dtype=float).copy();front,rear,cy,top=self.bounds();edge,end,left,right,height=self.platform_bounds()
        # Guard the departing edge: place the descending foot beyond its vertical face.
        if left<p[1]<right and edge-.08<p[0]<edge+.04:p[0]=edge-.08
        if abs(p[1]-cy)<.3 and front-.08<p[0]<front+.04:p[0]=front-.08
        p[2]=height+.022 if edge<=p[0]<=end and left<=p[1]<=right else top+.022 if front<=p[0]<=rear and abs(p[1]-cy)<.3 else .02
        return p
    def body_height(self,x):return self.zref if self.departed else super().body_height(x)
    def body_pitch(self,x):return self.pref if self.departed else super().body_pitch(x)
