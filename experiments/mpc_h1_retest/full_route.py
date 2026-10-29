"""Five-placement MPC route candidate; abstract capacity-one transport."""
import json
import numpy as np
import mujoco as mj
from second_climb import SecondClimb,SecondGait
from platform_turn import wrap
from terrain_gait import smooth
from convex_mpc.gait import Gait

SURFACES=('test_block_geom','test_platform_geom','second_block_geom','second_platform_geom','plane5_geom','plane3_geom','plane4_geom','high_block_geom')
class FullRoute(SecondClimb):
    def enable_source_prefix(self):
        self.prefix=True;self.prefix_index=0;self.prefix_hold=None;self.prefix_start=0.
        self.prefix_cmd=np.zeros(3);self.placements=[];self.active={}
        # Original source-approach and placement-approach coordinates, rigidly transformed.
        self.prefix_targets=[('source_approach',(-.15,.9)),('source_transport',(.3,.08)),('P1_align',(.3,0.))]
        self.phase='source_approach'
    def prefix_command(self,data,speed,dt):
        name,xy=self.prefix_targets[self.prefix_index];self.phase=name
        w,x,y,z=data.qpos[3:7];yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        error=np.array(xy)-data.qpos[:2];vel=np.clip(1.2*error,-speed,speed)
        c,s=np.cos(yaw),np.sin(yaw)
        cmd=np.array([c*vel[0]+s*vel[1],-s*vel[0]+c*vel[1],np.clip(-1.5*yaw,-.6,.6)])
        self.prefix_cmd+=np.clip(cmd-self.prefix_cmd,-np.array([1.,.4,.8])*dt,np.array([1.,.4,.8])*dt)
        supported=all(k in self.last_support and data.time-self.last_support[k][0]<.4 and abs(self.last_support[k][1])<.015 for k in ('FL','FR','RL','RR'))
        reached=np.linalg.norm(error)<.03 and abs(yaw)<np.deg2rad(3) and supported
        if reached:
            if self.prefix_hold is None:self.prefix_hold=float(data.time)
            if data.time-self.prefix_hold>=.4:
                self.events.append(dict(event=name+'_complete',time=float(data.time),position=data.qpos[:3].tolist()))
                if self.prefix_index==0:self.transfer('pickup','test_block')
                if self.prefix_index==1:self.transfer('place','test_block',[1.2,0.,.075],1)
                self.prefix_index+=1;self.prefix_hold=None;self.prefix_start=float(data.time)
                if self.prefix_index==len(self.prefix_targets):
                    self.prefix=False;self.phase='ascent'
        else:self.prefix_hold=None
        if data.time-self.prefix_start>20:self.failure=name+'_timeout'
        self.log.append(dict(time=float(data.time),phase=self.phase,yaw=float(yaw),command=self.prefix_cmd.tolist(),carried=self.carried))
        return tuple(self.prefix_cmd)
    def __init__(self):
        super().__init__();self.full=False;self.route_index=0;self.carried=None;self.placements=[dict(index=1,block='test_block',position=[1.2,0,.075],time=0.,kind='initial_preplaced_P1')]
        self.active={'test_block_geom':1};self.seen={i:set() for i in range(1,6)};self.contact_log=[];self.route_hold=None;self.last_support={};self.phase_start=0.
        # name, local xy, yaw, support top, event, ascending edges (axis, sign, baseheight, edges)
        self.route=[
          ('P3_to_plane5',(-.5,-2.05),-np.pi/2,.6,'pickup_high',(1,-1,0.,[-.3,.3,.8,1.4])),
          ('plane5_turn',(-.5,-2.05),np.pi/2,.6,None,None),
          ('plane5_return',(-.5,.8),np.pi/2,0.,'stage_high_pick_orange',None),
          # Clear the staged high block with the whole leg sweep before going north.
          ('ground_east_clear',(.5,.8),0.,0.,None,None),
          ('ground_north',(.5,1.65),0.,0.,None,None),
          ('P4_place_runup',(2.7,1.65),0.,0.,'place_orange',None),
          ('return_high_mid',(.5,1.65),np.pi,0.,None,None),
          ('retrieve_high',(.25,1.6),np.pi,0.,'pickup_high',None),
          ('carry_high_north_mid',(.5,1.65),0.,0.,None,None),
          ('P4_ground_align',(2.7,1.65),-np.pi/2,0.,None,None),
          ('P4_climb_plane1',(2.7,-.6),-np.pi/2,.3,'place_high',(1,-1,0.,[-1.1,-.5])),
          ('plane3_lane',(2.05,-.6),-np.pi/2,.3,None,None),
          ('plane3_climb',(1.98,-2.15),-np.pi/2,.45,None,(1,-1,.3,[1.8])),
          ('plane3_turn',(1.98,-2.15),0.,.45,None,None),
          ('P5_climb_plane4',(3.55,-2.2),0.,.75,None,(0,1,.45,[2.5,3.1])),
        ]
    def transfer(self,kind,body,pos=None,index=None):
        m,d=self.model,self.data;g=m.geom(body+'_geom').id;j=m.body(body).jntadr[0];qa=m.jnt_qposadr[j];va=m.jnt_dofadr[j]
        delta=getattr(self,'placement_perturbations',{}).get(str(index),[0.,0.,0.]) if index else [0.,0.,0.]
        if index:pos=[pos[0]+delta[0],pos[1]+delta[1],pos[2]]
        if kind=='pickup':
            if self.carried is not None:raise RuntimeError('capacity_one_violation')
            for con in d.contact:
                if g in (con.geom1,con.geom2):
                    other=con.geom2 if con.geom1==g else con.geom1
                    if 0<m.geom_bodyid[other]<m.body('test_block').id:raise RuntimeError('pickup_while_robot_attached')
            if np.linalg.norm(d.qpos[:2]-d.geom_xpos[g,:2])>1.25:raise RuntimeError('pickup_too_far')
            self.carried=body;pos=[50.+g,0.,float(m.geom_size[g,2])]
        else:
            if self.carried!=body:raise RuntimeError('place_without_carried_object')
            for foot in self.feet.values():
                if np.all(np.abs(d.geom_xpos[foot,:2]-np.array(pos[:2]))<m.geom_size[g,:2]+.04):raise RuntimeError('placement_overlaps_robot_feet')
            self.carried=None
        angle=np.deg2rad(delta[2])/2
        physics=None
        if index and getattr(self,'placement_physics',{}):
            from placement_physics import apply_properties
            physics=apply_properties(m,d,body,self.placement_physics[str(index)])
        d.qpos[qa:qa+7]=[*pos,np.cos(angle),0.,0.,np.sin(angle)];d.qvel[va:va+6]=0.;mj.mj_forward(m,d)
        e=dict(event=kind,block=body,time=float(d.time),position=list(pos),robot_position=d.qpos[:3].tolist(),carried=self.carried,index=index)
        self.events.append(e)
        if physics is not None:
            self.events.append(dict(event='placement_physics',index=index,**physics))
        if index:
            if index!=len(self.placements)+1:raise RuntimeError('placement_order_violation')
            self.placements.append(e);self.active[body+'_geom']=index
    def command(self,data,ready,speed,dt):
        if getattr(self,'prefix',False):return self.prefix_command(data,speed,dt)
        if not self.full:return super().command(data,ready,speed,dt)
        name,xy,heading,level,event,edges=self.route[self.route_index];self.phase=name
        w,x,y,z=data.qpos[3:7];yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z));error=np.array(xy)-data.qpos[:2]
        vel=np.clip(1.2*error,-speed,speed);yawerror=wrap(heading-yaw)
        if abs(yawerror)>.3:vel*=.15
        c,s=np.cos(yaw),np.sin(yaw);cmd=np.array([c*vel[0]+s*vel[1],-s*vel[0]+c*vel[1],np.clip(1.5*yawerror,-.6,.6)])
        self.cv+=np.clip(cmd-self.cv,-np.array([1.,.4,.8])*dt,np.array([1.,.4,.8])*dt)
        supported=all(k in self.last_support and data.time-self.last_support[k][0]<.4 and abs(self.last_support[k][1]-level)<.015 for k in ('FL','FR','RL','RR'))
        reached=np.linalg.norm(error)<.055 and abs(yawerror)<np.deg2rad(5) and supported
        if reached:
            if self.route_hold is None:self.route_hold=float(data.time)
            dwell=2. if self.route_index==len(self.route)-1 else .4
            if data.time-self.route_hold>=dwell:
                self.events.append(dict(event=name+'_complete',time=float(data.time),position=data.qpos[:3].tolist()))
                if event=='pickup_high':self.transfer('pickup','high_block')
                elif event=='stage_high_pick_orange':
                    self.transfer('stage','high_block',[-.5,1.6,.15]);self.transfer('pickup','second_block')
                elif event=='place_orange':self.transfer('place','second_block',[2.7,.8,.075],4)
                elif event=='place_high':self.transfer('place','high_block',[2.8,-2.2,.45],5)
                self.route_index+=1;self.route_hold=None;self.phase_start=float(data.time)
                if self.route_index==len(self.route):
                    self.done=len(self.placements)==5 and self.carried is None and all(len(v)==4 for v in self.seen.values())
                    if not self.done:self.failure='incomplete_five_placement_support'
                    self.phase='complete'
        else:self.route_hold=None
        if data.time-self.phase_start>25:self.failure=name+'_timeout'
        self.log.append(dict(time=float(data.time),phase=self.phase,yaw=float(yaw),command=self.cv.tolist(),carried=self.carried))
        return tuple(self.cv)
    def observe(self,model,data,feet):
        self.model,self.data,self.feet=model,data,feet
        if round(data.time/.001)%1000==0:
            (self.output/"progress.json").write_text(json.dumps(dict(time=float(data.time),phase=self.phase,position=data.qpos[:3].tolist(),placements=len(self.placements),carried=self.carried)))
        if self.phase=='turn' and self.carried is None and len(self.placements)==1:self.transfer('pickup','second_block')
        if not self.placed and self.departed and self.index>=2:
            self.transfer('place','second_block',[-.4,0.,.075],2);self.placed=True;self.transfer('pickup','test_block')
        if self.second and not self.full and data.qpos[1]<=0. and data.qpos[2]>.38:
            self.transfer('place','test_block',[-.5,-1.1,.375],3)
            self.full=True;self.phase_start=float(data.time);self.phase=self.route[0][0];self.done=False
            self.events.append(dict(event='full_route_handoff',time=float(data.time),position=data.qpos[:3].tolist()))
        for ci in range(data.ncon):
            con=data.contact[ci]
            if con.efc_address<0:continue
            f=np.zeros(6);mj.mj_contactForce(model,data,ci,f)
            if f[0]<=5 or abs(con.frame[2])<.7:continue
            for k,foot in feet.items():
                if foot not in (con.geom1,con.geom2):continue
                other=con.geom2 if con.geom1==foot else con.geom1;name=model.geom(other).name
                self.last_support[k]=(float(data.time),float(con.pos[2]))
                if name in self.active:
                    local=data.geom_xmat[other].reshape(3,3).T@(con.pos-data.geom_xpos[other])
                    if abs(local[2]-model.geom_size[other,2])<.008:self.seen[self.active[name]].add(k)
        if round(data.time/.001)%20==0:self.contact_log.append(dict(time=float(data.time),phase=self.phase,support=self.last_support.copy(),placements={str(k):sorted(v) for k,v in self.seen.items()},block_poses={b:data.xpos[model.body(b).id].tolist() for b in ('test_block','second_block','high_block')}))

class FullGait(SecondGait):
    def in_prefix(self):return self.route_controller is not None and getattr(self.route_controller,'prefix',False)
    def compute_swing_traj_and_touchdown(self,go2,leg):
        if self.in_prefix():return self.raw_swing_plan(go2,leg)
        return super().compute_swing_traj_and_touchdown(go2,leg)
    def compute_touchdown_world_for_traj_purpose_only(self,go2,leg):
        if self.in_prefix():
            if getattr(self,'world_prediction_velocity',False):
                from prediction_velocity import touchdown_world
                return touchdown_world(self,go2,leg)
            return Gait.compute_touchdown_world_for_traj_purpose_only(self,go2,leg)
        return super().compute_touchdown_world_for_traj_purpose_only(go2,leg)
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.route_controller=None;self.was_full=False
    def update_support(self,feet):
        r=self.route_controller
        if r is None or not r.full:return super().update_support(feet)
        if not self.was_full:self.zref=float(self.data.qpos[2]);self.pref=0.;self.was_full=True
        for k,(t,h) in r.last_support.items():self.levels[k]=float(np.clip(h,0,.75))
        front=(self.levels['FL']+self.levels['FR'])/2;rear=(self.levels['RL']+self.levels['RR'])/2
        self.zref+=float(np.clip(.27+(front+rear)/2-self.zref,-.00125,.00125));self.pref+=float(np.clip(np.clip(np.arctan2(rear-front,.4),-.3,.3)-self.pref,-.005,.005))
        self.reference_log.append(dict(time=float(self.data.time),phase=r.phase,zref=self.zref,pref=self.pref,levels=self.levels.copy()))
    def target(self,p):
        r=self.route_controller
        if r is None or not r.full:return super().target(p)
        p=np.array(p,dtype=float).copy();stage=r.route[min(r.route_index,len(r.route)-1)];edges=stage[5]
        if edges:
            axis,sign,base,es=edges;u=sign*p[axis]
            for e in es:
                if e-.12<u<e+.06:u=e+.06
            p[axis]=sign*u
        elif stage[0]=='plane5_return':
            u=-p[1]
            for e in (1.4,.8,.3,-.3):
                if e-.08<u<e+.04:u=e-.08
            p[1]=-u
            if getattr(self,'descent_block_side_inset',False):
                # Keep nearby lateral steps on the measured bridge, rather than
                # lowering a foot beside it while the other feet span platforms.
                g=self.model.geom('second_block_geom').id
                c=self.data.geom_xpos[g];size=self.model.geom_size[g]
                rotation=self.data.geom_xmat[g].reshape(3,3)
                lateral=rotation[:2,0];lateral=lateral/np.linalg.norm(lateral)
                longitudinal=np.array([-lateral[1],lateral[0]])
                delta=p[:2]-c[:2];x=float(delta@lateral);y=float(delta@longitudinal)
                if abs(y)<size[1]-.02 and size[0]-.03<abs(x)<size[0]+.06:
                    p[:2]+=(np.clip(x,-size[0]+.03,size[0]-.03)-x)*lateral
        h=0.
        for name in SURFACES:
            g=self.model.geom(name).id;c=self.data.geom_xpos[g];size=self.model.geom_size[g]
            if np.all(np.abs(p[:2]-c[:2])<=size[:2]):h=max(h,float(c[2]+size[2]))
        p[2]=h+.022;return p
    def body_height(self,x):
        if self.in_prefix():return .27
        r=self.route_controller
        if r is None or not r.full:return super().body_height(x)
        edges=r.route[min(r.route_index,len(r.route)-1)][5]
        if edges:
            axis,sign,base,es=edges;u=sign*self.data.qpos[axis]
            return .27+base+.15*sum(smooth((u-(e-.5))/.6) for e in es)
        return self.zref
    def body_pitch(self,x):
        if self.in_prefix():return 0.
        r=self.route_controller
        if r is None or not r.full:return super().body_pitch(x)
        edges=r.route[min(r.route_index,len(r.route)-1)][5]
        if edges:
            axis,sign,base,es=edges;u=sign*self.data.qpos[axis]
            lead=.45 if getattr(self,'early_ascent_pitch',False) and r.phase=='plane3_climb' else .25
            return -.25*sum(smooth((u-(e-lead))/.2)-smooth((u-(e+.15))/.2) for e in es)
        return self.pref
