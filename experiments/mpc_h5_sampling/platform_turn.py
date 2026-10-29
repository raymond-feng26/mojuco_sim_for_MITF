"""Platform-only clockwise half-turn and short return leg, no state writes."""
import numpy as np

def wrap(x):return np.arctan2(np.sin(x),np.cos(x))
class PlatformTurn:
    def __init__(self):
        self.phase='ascent';self.events=[];self.log=[];self.v=.4;self.w=0.
        self.unwrapped=None;self.last_yaw=None;self.stable_since=None
        self.done=False;self.failure=None
    def command(self,data,ready,speed,dt):
        t=float(data.time);w,x,y,z=data.qpos[3:7]
        yaw=float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
        self.unwrapped=yaw if self.unwrapped is None else self.unwrapped+wrap(yaw-self.last_yaw)
        self.last_yaw=yaw
        if self.phase=='ascent' and ready:
            self.phase='turn';self.started=t
            self.events.append(dict(event='turn_start',time=t,position=data.qpos[:3].tolist(),yaw=yaw))
        desired_v=speed;desired_w=0.
        return_heading=0. if getattr(self,'reverse_first_descent',False) else -np.pi
        if self.phase=='turn':
            error=return_heading-self.unwrapped
            desired_v=.1;desired_w=float(np.clip(1.5*error,-.6,.6))
            if abs(error)<np.deg2rad(5):
                if self.stable_since is None:self.stable_since=t
                if t-self.stable_since>=.2:
                    self.phase='return';self.return_start=data.qpos[:2].copy();self.return_time=t
                    self.events.append(dict(event='turn_complete',time=t,position=data.qpos[:3].tolist(),yaw=yaw))
            else:self.stable_since=None
            if t-self.started>12:self.failure='platform_turn_timeout'
        if self.phase=='return':
            desired_v=-.4 if getattr(self,'reverse_first_descent',False) else .4;desired_w=float(np.clip(1.5*wrap(return_heading-yaw),-.4,.4))
            progress=float(self.return_start[0]-data.qpos[0])
            if progress>=.4 and t-self.return_time>=1 and abs(wrap(return_heading-yaw))<np.deg2rad(5):
                self.done=True;self.phase='complete'
                self.events.append(dict(event='return_complete',time=t,position=data.qpos[:3].tolist(),yaw=yaw,return_progress=progress))
            if t-self.return_time>6:self.failure='platform_return_timeout'
        self.v+=float(np.clip(desired_v-self.v,-dt,dt))
        self.w+=float(np.clip(desired_w-self.w,-.8*dt,.8*dt))
        # Until the entry gate, preserve the established ascent command exactly.
        cmd=(speed,0.,0.) if self.phase=='ascent' else (self.v,0.,self.w)
        self.log.append(dict(time=t,phase=self.phase,yaw=yaw,unwrapped_yaw=float(self.unwrapped),command=list(cmd)))
        return cmd
