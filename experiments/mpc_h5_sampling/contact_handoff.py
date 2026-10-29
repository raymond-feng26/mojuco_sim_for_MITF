"""Contact-gated virtual trot clock, enabled only for the new high-platform descent."""
import numpy as np
import mujoco as mj
from full_route import FullGait
from convex_mpc.gait import Gait
from convex_mpc.leg_controller import LegController
LEGS=('FL','FR','RL','RR')


def support_anchor(points,query,inward=.2):
    """Project into the measured support hull, then move20% toward its centroid."""
    pts=sorted(set(map(tuple,points)))
    def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    def half(seq):
        h=[]
        for p in seq:
            while len(h)>=2 and cross(h[-2],h[-1],p)<=0:h.pop()
            h.append(p)
        return h
    hull=np.array(half(pts)[:-1]+half(pts[::-1])[:-1])
    if len(hull)<3:return np.mean(points,axis=0)
    q=np.array(query).copy();centroid=hull.mean(axis=0)
    if not all(cross(a,b,q)>=-1e-9 for a,b in zip(hull,np.roll(hull,-1,axis=0))):
        candidates=[]
        for a,b in zip(hull,np.roll(hull,-1,axis=0)):
            v=b-a;u=np.clip(np.dot(q-a,v)/np.dot(v,v),0,1);candidates.append(a+u*v)
        q=min(candidates,key=lambda p:np.linalg.norm(p-q))
    return (1-inward)*q+inward*centroid

class ContactGait(FullGait):
    def body_height(self,x):
        if getattr(self,'anticipatory_descent',False) and self.route_controller.phase=='plane5_return':
            from terrain_gait import smooth
            # Same prospective height-ramp idea as ascent, applied before descending edges.
            return .27+.6-.15*sum(smooth((self.data.qpos[1]-(edge-.35))/.5) for edge in (-1.4,-.8,-.3,.3))
        return super().body_height(x)
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.engaged=False;self.clock=0.;self.wall=None;self.blocked=False;self.wait_since=None
        self.loaded={k:False for k in LEGS};self.since={k:None for k in LEGS};self.last={k:-1. for k in LEGS}
        self.events=[];self.gate_log=[];self.force_log=[];self.command_scale=1.;self.contact_active=False;self.last_force_signature=None;self.hold_target=None;self.hold_id=None;self.hold_log=[];self.retarget=False;self.pending_landings={};self.reach_relief=False;self.reach_offset=0.;self.reach_wait=None;self.reach_time=None;self.reach_log=[]
    def update_support(self,feet):
        self.feet=feet
        super().update_support(feet)
        t=float(self.data.time);dt=.005 if self.wall is None else t-self.wall;self.wall=t
        active=(self.route_controller.phase=='plane5_return'
                or (getattr(self,'first_descent_handoff',False) and self.route_controller.phase in ('centerline','descend')
                    and (not getattr(self,'first_descent_edge_only',False) or getattr(self,'first_descent_armed',False)))
                or (getattr(self,'late_ascent_handoff',False) and self.route_controller.phase=='plane3_climb'
                    and (not getattr(self,'late_ascent_edge_only',False) or getattr(self,'ascent_edge_armed',False))))
        self.contact_active=active
        if active and not self.engaged:
            self.engaged=True;self.clock=t-dt;self.events.append(dict(event='activate',time=t))
        if not self.engaged:return
        desired_frequency=getattr(self,'descent_frequency',3.) if active else 3.
        if getattr(self,'slow_late_ascent',False) and self.route_controller.phase=='plane3_climb':desired_frequency=1.5
        if self.gait_hz!=desired_frequency and np.all(Gait.compute_contact_table(self,self.clock,0,1)):
            old_period=self.gait_period
            Gait.__init__(self,desired_frequency,self.gait_duty)
            self.clock*=self.gait_period/old_period
            self.events.append(dict(event='descent_frequency',time=t,frequency=desired_frequency,clock=self.clock))
        now={k:False for k in LEGS}
        for ci in range(self.data.ncon):
            con=self.data.contact[ci]
            if con.efc_address<0 or abs(con.frame[2])<.7:continue
            other_names=[self.model.geom(g).name for g in (con.geom1,con.geom2)]
            if not any(n in ('floor','test_block_geom','test_platform_geom','second_block_geom','second_platform_geom','plane5_geom','plane3_geom','plane4_geom') for n in other_names):continue
            f=np.zeros(6);mj.mj_contactForce(self.model,self.data,ci,f)
            if f[0]<=5:continue
            for k,g in feet.items():
                if g in (con.geom1,con.geom2):now[k]=True;self.last[k]=t
        for k in LEGS:
            self.loaded[k]=t-self.last[k]<=.01
            if now[k]:
                if self.since[k] is None:self.since[k]=t
            else:self.since[k]=None
        old=Gait.compute_contact_table(self,self.clock,0,1).ravel()
        nxt=Gait.compute_contact_table(self,self.clock+dt,0,1).ravel()
        outgoing=(old==1)&(nxt==0);receiving=np.flatnonzero(nxt==1)
        ready=all(self.since[LEGS[i]] is not None and t-self.since[LEGS[i]]>=.02 for i in receiving)
        if self.wait_since is not None:
            ready=ready and np.linalg.norm(self.data.qvel[:2])<.25 and abs(self.data.qvel[2])<.2
        self.blocked=bool(active and np.any(outgoing) and not ready)
        if self.blocked:
            if self.wait_since is None:
                self.wait_since=t;self.events.append(dict(event='wait',time=t,clock=self.clock,receiving=[LEGS[i] for i in receiving]))
            stage=getattr(self,'body_reach_stage',False) and getattr(self,'coord_wait',None)==self.wait_since and getattr(self,'coord_accepted',False)
            if stage and sum(self.loaded.values())<3:self.route_controller.failure='body_reach_support_loss'
            if t-self.wait_since>(2. if stage else .75):self.route_controller.failure='body_reach_timeout' if stage else 'contact_handoff_timeout'
        else:
            self.clock+=dt
            if self.wait_since is not None:
                self.events.append(dict(event='release',time=t,wait=t-self.wait_since));self.wait_since=None
        self.command_scale+=float(np.clip((0. if self.blocked else 1.)-self.command_scale,-3*dt,dt))
        self.gate_log.append(dict(time=t,clock=self.clock,blocked=self.blocked,loaded=self.loaded.copy(),confirmed={k:self.since[k] is not None and t-self.since[k]>=.02 for k in LEGS},scale=self.command_scale))
    def compute_contact_table(self,t0,dt,N):
        if not self.engaged:return super().compute_contact_table(t0,dt,N)
        if self.blocked:return np.repeat(Gait.compute_contact_table(self,self.clock,0,1),N,axis=1)
        clock=self.clock+(t0-self.wall)
        return Gait.compute_contact_table(self,clock,dt,N)
    def compute_swing_traj_and_touchdown(self,go2,leg):
        fn,pf=super().compute_swing_traj_and_touchdown(go2,leg)
        p0=go2.get_single_foot_state_in_world(leg)[0].copy()
        if (getattr(self,'first_descent_edge_only',False) and self.route_controller.phase in ('centerline','descend')
                and not getattr(self,'first_descent_armed',False) and p0[2]-pf[2]>.08):
            self.first_descent_armed=True
            self.events.append(dict(event='first_descent_edge_arm',time=float(self.data.time),leg=leg,start=p0.tolist(),target=pf.tolist()))
        if (getattr(self,'late_ascent_low_arc',False) and self.route_controller.phase=='plane3_climb'
                and pf[2]-p0[2]>.08):
            fn=self.make_swing_trajectory(p0,pf,self.swing_time,.1)
            self.plans[-1]['original_bump']=self.plans[-1]['bump']
            self.plans[-1]['bump']=.1
            self.events.append(dict(event='ascent_low_arc',time=float(self.data.time),leg=leg,start=p0.tolist(),target=pf.tolist(),bump=.1))
        if (getattr(self,'late_ascent_edge_only',False) and self.route_controller.phase=='plane3_climb'
                and not getattr(self,'ascent_edge_armed',False) and pf[2]-p0[2]>.08):
            self.ascent_edge_armed=True
            self.events.append(dict(event='ascent_edge_arm',time=float(self.data.time),leg=leg,start=p0.tolist(),target=pf.tolist()))
        if getattr(self,'rear_edge_swing',False) and self.contact_active and leg.startswith('R') and p0[2]-pf[2]>.08:
            from rear_edge_swing import delayed_drop
            if getattr(self,'rear_edge_landing',False):
                plane=self.model.geom('plane5_geom').id
                edge=self.data.geom_xpos[plane,1]+self.model.geom_size[plane,1]
                if p0[1]<edge and pf[1]>edge:pf=self.target(np.array([pf[0],max(pf[1],edge+.20),pf[2]]))
            fn=delayed_drop(p0,pf,self.swing_time)
            self.events.append(dict(event='rear_edge_swing',time=float(self.data.time),leg=leg,start=p0.tolist(),target=pf.tolist(),duration=self.swing_time))
        return fn,pf
    def compute_touchdown_world_for_traj_purpose_only(self,go2,leg):
        pf=super().compute_touchdown_world_for_traj_purpose_only(go2,leg)
        if getattr(self,'rear_edge_landing',False) and self.contact_active and leg.startswith('R'):
            p0=go2.get_single_foot_state_in_world(leg)[0]
            plane=self.model.geom('plane5_geom').id;edge=self.data.geom_xpos[plane,1]+self.model.geom_size[plane,1]
            if p0[2]-pf[2]>.08 and p0[1]<edge and pf[1]>edge:pf=self.target(np.array([pf[0],max(pf[1],edge+.20),pf[2]]))
        return pf
    def compute_current_mask(self,t):
        return self.compute_contact_table(t,0,1)
    def force_signature(self):
        mask=self.compute_current_mask(float(self.data.time)).ravel()
        return tuple(int(mask[i] and self.loaded[k]) for i,k in enumerate(LEGS))
    def force_refresh_needed(self):
        return self.contact_active and self.force_signature()!=self.last_force_signature
    def mask_unloaded(self,traj):
        if not self.contact_active:return
        # First force is applied NOW; midpoint prediction cannot unload a current stance foot.
        traj.contact_table[:,0]=self.force_signature()
        self.last_force_signature=self.force_signature()
    def stabilize_reference(self,traj,go2):
        if not self.contact_active or not self.blocked:
            self.clearance_transfer_target=None
            self.hold_target=None;self.hold_id=None;return
        points=np.array([self.data.geom_xpos[self.feet[k],:2] for k in LEGS if self.loaded[k]])
        if len(points)>=3:
            # Keep the saved COM position inside today's actual support polygon.
            current=go2.pos_com_world[:2] if self.hold_target is None else self.hold_target
            if getattr(self,'clearance_transfer_target',None) is not None:current=self.clearance_transfer_target
            # Apply the initial inset once; repeated contraction drifts a held target.
            safe=support_anchor(points,current,0. if self.hold_target is not None else .2)
            if self.hold_target is None:self.hold_target=safe
            else:
                delta=safe-self.hold_target;norm=np.linalg.norm(delta)
                self.hold_target+=delta*min(1.,.005/max(norm,1e-9))
        if self.hold_target is not None:
            traj.pos_traj_world[:2,:]=self.hold_target[:,None]
            traj.vel_traj_world[:2,:]=0.
            self.hold_log.append(dict(time=float(self.data.time),target=self.hold_target.tolist(),com=go2.pos_com_world.tolist(),velocity=go2.vel_com_world.tolist(),support=points.tolist()))
    def adjust_reach_reference(self,traj,go2=None):
        if not self.reach_relief or not self.contact_active:return
        t=float(self.data.time);dt=.005 if self.reach_time is None else t-self.reach_time;self.reach_time=t
        if getattr(self,'coordinated_reach',False):
            if not hasattr(self,'coord_offset'):self.coord_offset=np.zeros(3);self.coord_goal=None;self.coord_ref=None;self.coord_wait=None
            confirmed_support=sum(self.loaded[k] and self.since[k] is not None and t-self.since[k]>=.02 for k in LEGS)
            ready_to_adjust=confirmed_support>=3 and np.linalg.norm(self.data.qvel[:2])<.15 and abs(self.data.qvel[2])<.1
            retry=False
            if (getattr(self,'body_reach_retry',False) and self.coord_wait==self.wait_since
                    and not getattr(self,'coord_accepted',False) and hasattr(self,'coord_attempt_qpos')
                    and t-self.coord_attempt_time>=.1):
                delta=self.data.qpos[:19]-self.coord_attempt_qpos
                # A rejected local solve is stale after the physical pose has changed.
                retry=np.linalg.norm(delta[:3])>=.005 or np.linalg.norm(delta[3:7])>=.01 or np.max(np.abs(delta[7:19]))>=.03
            refresh=False
            if (getattr(self,'refresh_reach_target',False) and self.blocked
                    and self.coord_wait==self.wait_since and getattr(self,'coord_accepted',False)
                    and hasattr(self,'coord_attempt_target') and t-self.coord_attempt_time>=.1):
                latest=getattr(self,'touchdown_targets',{}).get(self.coord_attempt_leg)
                refresh=(latest is not None and not self.loaded[self.coord_attempt_leg]
                         and np.linalg.norm(latest-self.coord_attempt_target)>=.005)
            if self.blocked and t-self.wait_since>=.1 and ready_to_adjust and (self.coord_wait!=self.wait_since or retry or refresh):
                for leg,target in getattr(self,'touchdown_targets',{}).items():
                    j=self.model.joint(leg+'_calf_joint').id
                    if self.loaded[leg] or self.model.jnt_range[j,1]-self.data.qpos[self.model.jnt_qposadr[j]]>.03:continue
                    from body_reach import solve_body_reach
                    result=solve_body_reach(self.model,self.data,self.feet,leg,target,all_terrain=True)
                    self.coord_wait=self.wait_since
                    self.coord_attempt_time=t;self.coord_attempt_qpos=self.data.qpos[:19].copy()
                    self.coord_attempt_target=np.array(target).copy();self.coord_attempt_leg=leg
                    # A rejected refresh must not erase the previous accepted
                    # body goal or change this wait's existing deadline.
                    self.coord_accepted=result['accepted'] or (refresh and self.coord_accepted)
                    if result['accepted']:
                        requested=go2.pos_com_world+np.array(result['delta'])
                        self.coord_goal=requested.copy()
                        if self.coord_ref is None or not getattr(self,'advect_reach_reference',False):
                            self.coord_ref=traj.pos_traj_world[:,0].copy()
                    self.events.append(dict(event='body_reach_solution',time=t,leg=leg,retry=bool(retry),target_refresh=bool(refresh),target=np.array(target).tolist(),**result))
                    break
            native=traj.pos_traj_world[:,0].copy()
            if not self.blocked:self.coord_goal=None
            safe=sum(self.loaded.values())>=3 and np.linalg.norm(self.data.qvel[:2])<.15 and abs(self.data.qvel[2])<.1
            if self.coord_ref is not None:
                goal=native if self.coord_goal is None else self.coord_goal
                if getattr(self,'advect_reach_reference',False) and self.coord_goal is None:
                    # Restore a small correction relative to the moving nominal path,
                    # rather than chase that path at only the correction speed.
                    if safe or not self.blocked:self.coord_offset+=np.clip(-self.coord_offset,-.08*dt,.08*dt)
                    self.coord_ref=native+self.coord_offset
                elif safe or not self.blocked:self.coord_ref+=np.clip(goal-self.coord_ref,-.08*dt,.08*dt)
                self.coord_offset=self.coord_ref-native
                if not getattr(self,'body_reach_hold_only',False):traj.pos_traj_world[:,:]+=self.coord_offset[:,None]
                reset_tolerance=1e-12 if getattr(self,'advect_reach_reference',False) else .001
                if self.coord_goal is None and np.linalg.norm(self.coord_ref-native)<reset_tolerance:self.coord_ref=None
            self.reach_log.append(dict(time=t,coordinated=True,hold_only=getattr(self,'body_reach_hold_only',False),offset=self.coord_offset.tolist(),applied_offset=(np.zeros(3) if getattr(self,'body_reach_hold_only',False) else self.coord_offset).tolist(),goal=None if self.coord_goal is None else self.coord_goal.tolist(),safe=bool(safe)))
            return
        limited=[]
        if self.blocked and sum(self.loaded.values())>=3 and t-self.wait_since>=.1:
            if np.linalg.norm(self.data.qvel[:2])<.15 and abs(self.data.qvel[2])<.1:
                for leg in LEGS:
                    if self.loaded[leg]:continue
                    j=self.model.joint(leg+'_calf_joint').id
                    margin=self.model.jnt_range[j,1]-self.data.qpos[self.model.jnt_qposadr[j]]
                    if margin<.01:limited.append(leg)
        if limited:self.reach_wait=self.wait_since
        target=0.
        if self.blocked and self.reach_wait==self.wait_since:
            safe=sum(self.loaded.values())>=3 and np.linalg.norm(self.data.qvel[:2])<.15 and abs(self.data.qvel[2])<.1
            target=.02 if safe else self.reach_offset
        self.reach_offset+=float(np.clip(target-self.reach_offset,-.02*dt,.04*dt))
        original=float(traj.pos_traj_world[2,0]);traj.pos_traj_world[2,:]-=self.reach_offset
        if self.reach_offset or limited:
            self.reach_log.append(dict(time=t,limited=limited,offset=self.reach_offset,original_z=original,adjusted_z=float(traj.pos_traj_world[2,0]),blocked=self.blocked,loaded=self.loaded.copy()))
    def update_pending_prediction(self,traj,go2,dt):
        if getattr(self,'consistent_held_support',False) and self.contact_active and self.blocked:
            for k in LEGS:
                actual=go2.get_single_foot_state_in_world(k)[0]
                future=actual if self.loaded[k] else self.pending_landings.get(k,actual)
                lever=getattr(traj,'r_'+k.lower()+'_foot_world')
                lever[:,0]=actual-go2.pos_com_world
                lever[:,1:]=np.asarray(future)[:,None]-traj.pos_traj_world[:,1:]
            traj._continuousDynamics(go2);traj._discreteDynamics(dt)
            return
        changed=False
        for k,target in self.pending_landings.items():
            if self.loaded[k]:continue
            lever=getattr(traj,'r_'+k.lower()+'_foot_world')
            lever[:,1:]=np.asarray(target)[:,None]-traj.pos_traj_world[:,1:]
            changed=True
        if changed:
            traj._continuousDynamics(go2);traj._discreteDynamics(dt)
    def record_force(self,force,go2):
        if not self.contact_active:return
        self.force_log.append(dict(time=float(self.data.time),clock=self.clock,blocked=self.blocked,
            stance=self.compute_current_mask(float(self.data.time)).ravel().tolist(),
            loaded=self.loaded.copy(),qp_mask=list(self.last_force_signature),force=force.tolist(),
            com=go2.pos_com_world.tolist(),com_velocity=go2.vel_com_world.tolist()))

class ContactLegController(LegController):
    def __init__(self):
        super().__init__();self.pending_since={};self.events=[];self.lowering={};self.clearance={};self.feedback={};self.preload_since={}
    def compute_leg_torque(self,leg,go2,gait,contact_force,current_time):
        clock=current_time  # Pauses occur only in all-stance overlap; swing duration stays wall-time.
        out=super().compute_leg_torque(leg,go2,gait,contact_force,clock)
        i=LEGS.index(leg)
        pending=gait.contact_active and gait.compute_current_mask(clock).ravel()[i] and not gait.loaded[leg]
        target=getattr(self,leg+'_td_pos',None)
        if pending and target is not None:
            if not hasattr(gait,'touchdown_targets'):gait.touchdown_targets={}
            gait.touchdown_targets[leg]=target.copy()
            if leg not in self.pending_since:self.pending_since[leg]=current_time
            pos,vel=go2.get_single_foot_state_in_world(leg)
            if gait.retarget and leg not in self.lowering:
                candidate=gait.target(pos)
                if .08<target[2]-candidate[2]<.21 and np.linalg.norm(candidate[:2]-pos[:2])<.13:
                    self.lowering[leg]=(current_time,pos.copy(),candidate.copy())
                    setattr(self,leg+'_td_pos',candidate.copy())
                    gait.pending_landings[leg]=candidate.copy()
                    self.events.append(dict(event='lower_surface_retarget',time=current_time,leg=leg,old=target.tolist(),start=pos.tolist(),target=candidate.tolist()))
            desired_velocity=np.zeros(3)
            if leg in self.lowering:
                start,p0,pf=self.lowering[leg];u=float(np.clip((current_time-start)/.2,0,1))
                target=p0+(pf-p0)*(u*u*(3-2*u))
                desired_velocity=(pf-p0)*(6*u*(1-u)/.2)
                if u==1:target=target.copy();target[2]-=min(.02,.03*max(0,current_time-start-.2))
            else:
                target=target.copy();target[2]-=min(.02,.03*(current_time-self.pending_since[leg]))
            if getattr(gait,'link_clearance',False) and leg.startswith('R') and leg not in self.clearance and gait.blocked and sum(gait.loaded.values())>=3 and current_time-gait.wait_since>=.1:
                j=gait.model.joint(leg+'_calf_joint').id
                margin=gait.model.jnt_range[j,1]-gait.data.qpos[gait.model.jnt_qposadr[j]]
                hits=[]
                for ci in range(gait.data.ncon):
                    con=gait.data.contact[ci];gs=(int(con.geom1),int(con.geom2))
                    if gait.feet[leg] in gs:continue
                    if not any(gait.model.body(gait.model.geom_bodyid[g]).name==leg+'_calf' for g in gs):continue
                    if not any(gait.model.geom(g).name=='plane5_geom' for g in gs):continue
                    f=np.zeros(6);mj.mj_contactForce(gait.model,gait.data,ci,f)
                    if f[0]>5:hits.append(float(f[0]))
                if hits and margin>.05 and np.linalg.norm(gait.data.qvel[:2])<.15 and abs(gait.data.qvel[2])<.1:
                    p0=pos.copy();p1=p0+np.array([0.,0.,.04])
                    direction=gait.data.xmat[1].reshape(3,3)[:,0].copy();direction[2]=0.;direction/=np.linalg.norm(direction)
                    p2=p1+.06*direction;pf=gait.target(p2);pf[2]-=.01
                    self.clearance[leg]=(current_time,[p0,p1,p2,pf])
                    if getattr(gait,'clearance_feedback',False):
                        from clearance_feedback import ClearanceFeedback
                        self.feedback[leg]=ClearanceFeedback([p0,p1,p2,pf],current_time)
                        if getattr(gait,'clearance_body_transfer',False) and gait.hold_target is not None:
                            gait.clearance_transfer_target=gait.hold_target.copy()+.03*direction[:2]
                            self.events.append(dict(event='clearance_body_transfer',time=current_time,requested=gait.clearance_transfer_target.tolist(),origin=gait.hold_target.tolist()))
                    gait.pending_landings[leg]=pf.copy()
                    self.events.append(dict(event='calf_clearance_start',time=current_time,leg=leg,contact_forces=hits,waypoints=[p.tolist() for p in (p0,p1,p2,pf)]))
            if leg in self.clearance:
                start,points=self.clearance[leg];elapsed=current_time-start
                durations=(.15,.2,.15);segment=0
                for duration in durations[:-1]:
                    if elapsed<duration:break
                    elapsed-=duration;segment+=1
                u=float(np.clip(elapsed/durations[segment],0.,1.));p0,pf=points[segment:segment+2]
                target=p0+(pf-p0)*(u*u*(3-2*u));desired_velocity=(pf-p0)*6*u*(1-u)/durations[segment]
                if leg in self.feedback:
                    terrain=gait.model.geom('plane5_geom').id
                    geoms=[g for g in range(gait.model.ngeom) if gait.model.body(gait.model.geom_bodyid[g]).name==leg+'_calf' and g!=gait.feet[leg] and gait.model.geom_contype[g]]
                    gap=min(mj.mj_geomDistance(gait.model,gait.data,g,terrain,.2,None) for g in geoms)
                    feedback=self.feedback[leg]
                    target,desired_velocity=feedback.update(current_time,pos,gap,sum(gait.loaded.values())>=3)
                    self.events.append(dict(event='clearance_feedback',time=current_time,leg=leg,phase=feedback.phase,gap=float(gap),position=pos.tolist(),target=target.tolist(),supported=sum(gait.loaded.values())>=3))
            gravity,C,_=go2.compute_dynamcis_terms();sl=slice(6+3*i,9+3*i)
            preload=0.
            if getattr(gait,'touchdown_preload',False) and gait.blocked and sum(gait.loaded.values())>=3 and current_time-gait.wait_since>=.1 and np.linalg.norm(gait.data.qvel[:2])<.15 and abs(gait.data.qvel[2])<.1:
                foot_contact=False
                for ci in range(gait.data.ncon):
                    con=gait.data.contact[ci]
                    if con.efc_address<0 or gait.feet[leg] not in (con.geom1,con.geom2) or abs(con.frame[2])<.7:continue
                    other=int(con.geom2 if con.geom1==gait.feet[leg] else con.geom1)
                    if gait.model.geom(other).name not in ('floor','test_block_geom','test_platform_geom','second_block_geom','second_platform_geom','plane5_geom','plane3_geom','plane4_geom'):continue
                    f=np.zeros(6);mj.mj_contactForce(gait.model,gait.data,ci,f)
                    if f[0]>.1:foot_contact=True
                if foot_contact:
                    if leg not in self.preload_since:self.preload_since[leg]=current_time
                    preload=4.*float(np.clip((current_time-self.preload_since[leg])/.1,0,1))
                else:self.preload_since.pop(leg,None)
            else:self.preload_since.pop(leg,None)
            out.tau=go2.compute_3x3_foot_Jacobian_world(leg).T@(200*(target-pos)+20*(desired_velocity-vel)+np.array([0.,0.,-preload]))+(C@go2.current_config.get_dq()+gravity)[sl]
            out.pos_des=target;out.vel_des=desired_velocity
            joint_ids=[gait.model.joint(leg+'_'+name+'_joint').id for name in ('hip','thigh','calf')]
            qa=gait.model.jnt_qposadr[joint_ids];da=gait.model.jnt_dofadr[joint_ids]
            self.events.append(dict(time=current_time,leg=leg,event='seek_touchdown',preload=preload,target=target.tolist(),position=pos.tolist(),
                velocity=vel.tolist(),desired_velocity=desired_velocity.tolist(),cartesian_request=(200*(target-pos)+20*(desired_velocity-vel)).tolist(),
                joint_q=gait.data.qpos[qa].tolist(),joint_dq=gait.data.qvel[da].tolist(),joint_range=gait.model.jnt_range[joint_ids].tolist(),
                constraint_torque=gait.data.qfrc_constraint[da].tolist(),raw_torque=out.tau.tolist(),
                jacobian_singular_values=np.linalg.svd(go2.compute_3x3_foot_Jacobian_world(leg),compute_uv=False).tolist(),
                mujoco_foot=gait.data.geom_xpos[gait.feet[leg]].tolist()))
        else:
            if hasattr(gait,'touchdown_targets'):gait.touchdown_targets.pop(leg,None)
            self.clearance.pop(leg,None)
            self.feedback.pop(leg,None)
            self.preload_since.pop(leg,None)
            self.pending_since.pop(leg,None);self.lowering.pop(leg,None);gait.pending_landings.pop(leg,None)
        return out
