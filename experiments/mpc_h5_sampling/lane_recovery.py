"""Bounded world-lane recovery after descent starts; no robot state writes."""
import numpy as np

class LaneRecovery:
    def __init__(self):
        self.blend=0.;self.lateral=0.;self.turn=0.
    def command(self,data,speed,active,dt=.02):
        if not active:return speed,0.,0.
        self.blend=min(1.,self.blend+dt/.5)
        w,x,y,z=data.qpos[3:7]
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        desired_lateral=float(np.clip(-.8*data.qpos[1]-.3*data.qvel[1],-.15,.15))*self.blend
        desired_turn=float(np.clip(-1.5*yaw,-.6,.6))*self.blend
        self.lateral+=float(np.clip(desired_lateral-self.lateral,-.3*dt,.3*dt))
        self.turn+=float(np.clip(desired_turn-self.turn,-.8*dt,.8*dt))
        # Interpolate from the original body-forward request to a world +X lane.
        vx_world=(1-self.blend)*speed*np.cos(yaw)+self.blend*speed
        vy_world=(1-self.blend)*speed*np.sin(yaw)+self.lateral
        return (np.cos(yaw)*vx_world+np.sin(yaw)*vy_world,
                -np.sin(yaw)*vx_world+np.cos(yaw)*vy_world,self.turn)
