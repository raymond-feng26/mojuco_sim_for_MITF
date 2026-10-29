"""Continuous second bridge climb after the accepted first approach."""
import numpy as np
import mujoco as mj
from platform_approach import Approach, ApproachGait
from platform_turn import wrap
from terrain_gait import smooth

class SecondClimb(Approach):
    def __init__(self):
        super().__init__();self.second=False;self.second_seen=set();self.platform_seen=set();self.inside_since=None;self.placed=False
    def command(self,data,ready,speed,dt):
        if not self.second:
            cmd=super().command(data,ready,speed,dt)
            if self.done:
                self.done=False;self.second=True;self.phase='second_climb';self.started_second=float(data.time)
                self.events.append(dict(event='second_climb_start',time=float(data.time),position=data.qpos[:3].tolist()))
            return cmd
        w,x,y,z=data.qpos[3:7];yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        vx=float(np.clip(1.2*(-.4-data.qpos[0]),-.1,.1));vy=-speed
        c,s=np.cos(yaw),np.sin(yaw)
        cmd=np.array([c*vx+s*vy,-s*vx+c*vy,np.clip(1.5*wrap(-np.pi/2-yaw),-.4,.4)])
        self.cv+=np.clip(cmd-self.cv,-np.array([1.,.4,.8])*dt,np.array([1.,.4,.8])*dt)
        if data.time-self.started_second>15:self.failure='second_climb_timeout'
        self.log.append(dict(time=float(data.time),phase=self.phase,yaw=float(yaw),command=self.cv.tolist()))
        return tuple(self.cv)
    def observe(self,model,data,feet):
        if not self.placed and self.departed and self.index>=2:
            # Planner-style block placement only, never reset the robot.
            j=model.joint('second_block_free').id;qa=model.jnt_qposadr[j];va=model.jnt_dofadr[j]
            data.qpos[qa:qa+7]=[-.4,0.,.075,1.,0.,0.,0.];data.qvel[va:va+6]=0.
            mj.mj_forward(model,data);self.placed=True
            self.events.append(dict(event='second_block_placed',time=float(data.time),robot_position=data.qpos[:3].tolist(),block_position=[-.4,0.,.075]))
        if not self.second:return
        ids=[model.geom(n).id for n in ('second_block_geom','second_platform_geom')]
        loads=[{k:0. for k in feet} for _ in ids]
        for ci in range(data.ncon):
            con=data.contact[ci]
            if con.efc_address<0:continue
            f=np.zeros(6);mj.mj_contactForce(model,data,ci,f)
            for j,g in enumerate(ids):
                if g not in (con.geom1,con.geom2):continue
                local=data.geom_xmat[g].reshape(3,3).T@(con.pos-data.geom_xpos[g])
                if abs(local[2]-model.geom_size[g,2])>.008 or f[0]<=1:continue
                for k,foot in feet.items():
                    if foot in (con.geom1,con.geom2):loads[j][k]+=float(f[0])
        for j,seen in enumerate((self.second_seen,self.platform_seen)):
            for k,v in loads[j].items():
                if v>1 and k not in seen:
                    seen.add(k);self.events.append(dict(event=('second_block_top' if j==0 else 'second_platform_top'),leg=k,time=float(data.time)))
        inside=all(-1.35<data.geom_xpos[g,0]<.55 and -3.05<data.geom_xpos[g,1]<-.35 for g in feet.values())
        if inside and all(v>1 for v in loads[1].values()) and self.inside_since is None:
            self.inside_since=float(data.time);self.events.append(dict(event='second_platform_all_loaded',time=float(data.time)))
        if self.inside_since is not None:
            if not inside:self.failure=self.failure or 'second_platform_exit'
            if data.time-self.inside_since>=2 and data.qpos[1]<=-1.2 and len(self.second_seen)==4:
                self.done=True;self.phase='complete';self.events.append(dict(event='second_platform_complete',time=float(data.time),position=data.qpos[:3].tolist()))

class SecondGait(ApproachGait):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.second=False
    def second_bounds(self):
        g=self.model.geom('second_block_geom').id;c=self.data.geom_xpos[g]
        return -c[1]-.3,-c[1]+.3,c[0],c[2]+.075
    def target(self,p):
        if not self.second:return super().target(p)
        p=np.array(p,dtype=float).copy();u=-p[1];front,rear,cx,top=self.second_bounds()
        if -1.4<p[0]<.6 and .3-.12<u<.3+.06:u=.36
        if .3<=u<=3.1 and -1.4<=p[0]<=.6:p[2]=.322
        else:
            if abs(p[0]-cx)<.26 and front-.12<u<front+.06:u=front+.06
            p[2]=top+.022 if front<=u<=rear and abs(p[0]-cx)<.3 else .02
        p[1]=-u;return p
    def body_height(self,x):
        if not self.second:return super().body_height(x)
        u=-self.data.qpos[1];front,_,_,top=self.second_bounds()
        return .27+top*smooth((u-(front-.5))/.6)+(.3-top)*smooth((u-(.3-.5))/.6)
    def body_pitch(self,x):
        if not self.second:return super().body_pitch(x)
        u=-self.data.qpos[1];front,_,_,_=self.second_bounds()
        return -.25*sum(smooth((u-(e-.25))/.2)-smooth((u-(e+.15))/.2) for e in (front,.3))
