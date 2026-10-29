"""H1-only geometry/measurement adapter. No gain or solver tuning."""
import json,math,types
from pathlib import Path
import numpy as np
import mujoco as mj

class Adapter:
    def __init__(self,path,output):
        self.spec=json.loads(Path(path).read_text());self.legacy=self.spec['group']=='legacy';self.output=output
        self.since=None;self.support=set();self.block_seen=set();self.physical=False;self.continuation=False;self.usable=False;self.completed=False
        self.max_disp=0.;self.max_tilt=0.;self.contacts=0;self.friction_min=1e9;self.friction_max=0.;self.success_time=None
    def edit_scene(self,scene):
        if not self.legacy:return
        r=self.spec['old'];world=scene.find('worldbody');block=world.find("body[@name='test_block']");geom=block.find('geom');side=float(r['block_side_m'])
        # Rotate old heading +90deg to +x; translate initial forward coordinate to zero.
        self.offset=-float(r['start_y']);bx=float(r['block_y'])+self.offset;by=-float(r['block_x']);yaw=math.radians(float(r['block_yaw_deg']))
        block.set('pos',f'{bx} {by} .075');block.set('quat',f'{math.cos(yaw/2)} 0 0 {math.sin(yaw/2)}')
        geom.set('size',f'{side/2} {side/2} .075')
        platform=world.find("body[@name='test_platform']");platform.set('pos',f'{self.offset+1.2} 0 .15');platform.find('geom').set('size','1.2 1.2 .15')
        for name in ('second_block','second_platform','plane5','plane3','plane4','high_block'):
            world.find(f"body[@name='{name}']").set('pos','100 100 10')
    def initialize_q(self,q):
        if self.legacy:
            r=self.spec['old'];q[:2]=[0,-float(r['start_x'])];yaw=math.radians(float(r['robot_yaw_deg'])-90)
            q[3:7]=[0,0,math.sin(yaw/2),math.cos(yaw/2)]
    def bind(self,model,data):
        self.block=model.body('test_block').id;self.bg=model.geom('test_block_geom').id;self.pg=model.geom('test_platform_geom').id
        self.initial=data.xpos[self.block,:2].copy()
        contact_ids=[g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
        (self.output/'h1_initial_physics.json').write_text(json.dumps(dict(block_mass=float(model.body_mass[self.block]),block_inertia=model.body_inertia[self.block].tolist(),block_half_size=model.geom_size[self.bg].tolist(),block_pose=data.xpos[self.block].tolist(),platform_center=data.geom_xpos[self.pg].tolist(),platform_half_size=model.geom_size[self.pg].tolist(),friction={str(g):model.geom_friction[g].tolist() for g in contact_ids},qpos=data.qpos.tolist()),indent=2))
    def geometry_adapter(self,gait):
        if not self.legacy:return
        # Only generalize the fixed .6m footprint; retain H5 edge offsets and yaw treatment.
        from platform_gait import PlatformGait
        def bounds(g):
            c=g.data.xpos[g.block];half=float(g.model.geom_size[self.bg,0]);return c[0]-half,c[0]+half,c[1],c[2]+g.height/2
        def target(g,p):
            p=np.array(p,dtype=float).copy();front,rear,cy,top=g.bounds();edge,end,left,right,height=g.platform_bounds();half=float(g.model.geom_size[self.bg,1])
            if left+.04<p[1]<right-.04 and edge-.12<p[0]<edge+.06:p[0]=edge+.06
            if edge<=p[0]<=end and left<=p[1]<=right:p[2]=height+.022
            else:
                if abs(p[1]-cy)<half-.04 and front-.12<p[0]<front+.06:p[0]=front+.06
                p[2]=top+.022 if front<=p[0]<=rear and abs(p[1]-cy)<half else .02
            return p
        gait.bounds=types.MethodType(bounds,gait);gait.target=types.MethodType(target,gait)
    def observe(self,m,d,roll,pitch,turn,platform_completed):
        if not self.legacy:
            self.completed=bool(platform_completed and turn.phase=='ascent')
            if self.completed:self.success_time=float(d.time)
            return self.completed
        t=float(d.time);pos=d.qpos[:3];c=d.geom_xpos[self.pg];size=m.geom_size[self.pg];margin=float(min(size[:2]-abs(pos[:2]-c[:2])))
        rotation=d.xmat[self.block].reshape(3,3);br=math.atan2(rotation[2,1],rotation[2,2]);bp=math.asin(float(np.clip(-rotation[2,0],-1,1)))
        self.max_disp=max(self.max_disp,float(np.linalg.norm(d.xpos[self.block,:2]-self.initial)));self.max_tilt=max(self.max_tilt,abs(br),abs(bp))
        legs=set();block_legs=set()
        for con in d.contact:
            if con.efc_address<0:continue
            self.contacts+=1;self.friction_min=min(self.friction_min,float(con.friction[0]));self.friction_max=max(self.friction_max,float(con.friction[0]))
            for surface,top,acc in [(self.pg,.3,legs),(self.bg,float(d.xpos[self.block,2]+.075),block_legs)]:
                if surface not in (con.geom1,con.geom2) or con.pos[2]<top-.025:continue
                other=con.geom2 if con.geom1==surface else con.geom1;name=m.body(m.geom_bodyid[other]).name
                if name in ('FL_calf','FR_calf','RL_calf','RR_calf'):acc.add(name)
        if self.since is None:self.block_seen.update(block_legs)
        inside=margin>=.12 and pos[2]>=.52 and max(abs(roll),abs(pitch))<=math.radians(30)
        if inside:
            if self.since is None:self.since=t;self.support=set()
            self.support.update(legs)
            if t-self.since>=.35 and len(self.support)==4:
                self.physical=True;w,x,y,z=d.qpos[3:7];yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
                self.continuation=abs(yaw)<=math.radians(20) and len(self.block_seen)>=2
                self.usable=self.continuation and self.max_disp<=.05 and self.max_tilt<=math.radians(10)
                self.completed=True;self.success_time=t;return True
        else:self.since=None;self.support=set()
        return False
    def finalize(self,summary,m,d):
        if self.completed:summary.update(status='pass',failure=None)
        summary.update(scope='H1 frozen MPC '+('legacy geometry and sampled parameters; execution configuration differs from old policy' if self.legacy else 'H5 source/P1 prefix replay; not independent evidence'),physical_success=self.physical if self.legacy else self.completed,continuation_success=self.continuation if self.legacy else self.completed,usable_success=self.usable if self.legacy else self.completed,success_time=self.success_time)
        if self.legacy:summary.update(block_contact_legs=sorted(self.block_seen),platform_support_legs=sorted(self.support),max_block_displacement=self.max_disp,max_block_tilt_deg=math.degrees(self.max_tilt),contact_friction_range=[self.friction_min,self.friction_max] if self.contacts else None)
        (self.output/'h1_result.json').write_text(json.dumps(summary,indent=2));return summary
