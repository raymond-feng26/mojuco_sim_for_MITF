"""Audited torque-driven integration of the MIT-licensed go2-convex-mpc.

No learned actor, root forces, or live state resets. Upstream control classes
are imported unchanged; this runner adds logging, safety, rendering and keys.
"""
import argparse,csv,hashlib,json,sys,time,threading
from pathlib import Path
import numpy as np
import mujoco as mj
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
UPSTREAM=ROOT/'experiments/go2_convex_mpc_upstream'
sys.path.insert(0,str(UPSTREAM/'src'))
from convex_mpc.go2_robot_data import PinGo2Model
from convex_mpc.mujoco_model import MuJoCo_GO2_Model
from convex_mpc.com_trajectory import ComTraj
from convex_mpc.centroidal_mpc import CentroidalMPC
from convex_mpc.leg_controller import LegController
from convex_mpc.gait import Gait

LEGS=('FL','FR','RL','RR')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scene',choices=('upstream','current'),default='upstream')
    p.add_argument('--speed',type=float,default=.4)
    p.add_argument('--duration',type=float,default=8.)
    p.add_argument('--video',action='store_true')
    p.add_argument('--audit-phase',action='append',default=[])
    p.add_argument('--slow-late-ascent',action='store_true')
    p.add_argument('--late-ascent-torque',action='store_true')
    p.add_argument('--late-ascent-handoff',action='store_true')
    p.add_argument('--late-ascent-edge-only',action='store_true')
    p.add_argument('--late-ascent-low-arc',action='store_true')
    p.add_argument('--early-ascent-pitch',action='store_true')
    p.add_argument('--match-foot-centers',action='store_true')
    p.add_argument('--complete-dynamics-bias',action='store_true')
    p.add_argument('--world-prediction-velocity',action='store_true')
    p.add_argument('--body-frame-foot-feedback',action='store_true')
    p.add_argument('--first-descent-edge-only',action='store_true')
    p.add_argument('--forward-ground-north',action='store_true')
    p.add_argument('--viewer',action='store_true')
    p.add_argument('--stop-at',type=float,default=None)
    p.add_argument('--start-at',type=float,default=0.)
    p.add_argument('--block-height',type=float,default=0.)
    p.add_argument('--block-mass',type=float,default=15.)
    p.add_argument('--block-friction',type=float,default=1.)
    p.add_argument('--second-block-mass',type=float,default=5.)
    p.add_argument('--high-block-mass',type=float,default=10.)
    p.add_argument('--platform-height',type=float,default=0.)
    p.add_argument('--platform-turn',action='store_true')
    p.add_argument('--platform-approach',action='store_true')
    p.add_argument('--second-climb',action='store_true')
    p.add_argument('--h5-route',action='store_true')
    p.add_argument('--source-prefix',action='store_true')
    p.add_argument('--trial-spec',type=Path)
    p.add_argument('--contact-handoff',action='store_true')
    p.add_argument('--first-descent-handoff',action='store_true')
    p.add_argument('--consistent-held-support',action='store_true')
    p.add_argument('--hold-braking',action='store_true')
    p.add_argument('--contact-torque',action='store_true')
    p.add_argument('--contact-retarget',action='store_true')
    p.add_argument('--contact-reach-relief',action='store_true')
    p.add_argument('--contact-link-clearance',action='store_true')
    p.add_argument('--contact-clearance-feedback',action='store_true')
    p.add_argument('--clearance-body-transfer',action='store_true')
    p.add_argument('--rear-edge-swing',action='store_true')
    p.add_argument('--rear-edge-landing',action='store_true')
    p.add_argument('--descent-frequency',type=float,default=3.)
    p.add_argument('--high-descent-speed',type=float)
    p.add_argument('--touchdown-preload',action='store_true')
    p.add_argument('--coordinated-reach',action='store_true')
    p.add_argument('--body-reach-stage',action='store_true')
    p.add_argument('--body-reach-retry',action='store_true')
    p.add_argument('--advect-reach-reference',action='store_true')
    p.add_argument('--body-reach-hold-only',action='store_true')
    p.add_argument('--anticipatory-descent',action='store_true')
    p.add_argument('--reverse-high-descent',action='store_true')
    p.add_argument('--descent-block-side-inset',action='store_true')
    p.add_argument('--reverse-first-descent',action='store_true')
    p.add_argument('--recover-transient-tilt',action='store_true')
    p.add_argument('--arena-friction',type=float,default=None)
    p.add_argument('--friction-scope',choices=('arena','global'),default='arena')
    p.add_argument('--block-dx',type=float,default=0.)
    p.add_argument('--block-dy',type=float,default=0.)
    p.add_argument('--movable',action='store_true')
    p.add_argument('--terrain-aware',action='store_true')
    p.add_argument('--descent-fix',action='store_true')
    p.add_argument('--refresh-reach-target',action='store_true')
    p.add_argument('--integrate-com-reference',choices=('off','late','all'),default='off')
    p.add_argument('--lane-recovery',action='store_true')
    p.add_argument('--landing-brake',action='store_true')
    p.add_argument('--landing-contact',choices=('off','hold','mask'),default='off')
    p.add_argument('--solver-iterations',type=int,default=1000)
    p.add_argument('--h1-case',type=Path,required=True)
    a=p.parse_args()
    from h1_adapter import Adapter
    h1=Adapter(a.h1_case,a.output)
    if not np.isfinite(a.block_friction) or a.block_friction<=0:p.error('block friction must be finite and positive')
    if any(not np.isfinite(m) or m<=0 for m in (a.block_mass,a.second_block_mass,a.high_block_mass)):
        p.error('block masses must be finite and positive')
    if a.body_reach_hold_only and not (a.body_reach_stage and a.coordinated_reach):p.error('hold-only comparison requires coordinated body stage')
    if a.body_reach_retry and not (a.body_reach_stage and a.coordinated_reach):p.error('body reach retry requires coordinated body stage')
    if a.advect_reach_reference and not a.coordinated_reach:p.error('advected reach reference requires coordinated reach')
    from trial_spec import read_trial
    trial=read_trial(a.trial_spec)
    if a.trial_spec and not a.source_prefix:p.error('trial spec requires full source prefix')
    if a.source_prefix and (not a.h5_route or not a.movable):p.error('source prefix requires movable H5 route')
    collision_audit=[]
    phase_control_audit=[]
    if a.contact_reach_relief and not a.contact_retarget:p.error("reach relief requires contact retarget")
    if a.contact_link_clearance and not a.contact_retarget:p.error("link clearance requires contact retarget")
    if a.contact_clearance_feedback and not a.contact_link_clearance:p.error("clearance feedback requires link clearance")
    if a.clearance_body_transfer and not a.contact_clearance_feedback:p.error("body transfer requires clearance feedback")
    if a.rear_edge_swing and not a.contact_handoff:p.error("rear edge swing requires contact handoff")
    if a.rear_edge_landing and not a.rear_edge_swing:p.error("rear edge landing requires rear edge swing")
    if not 1.<=a.descent_frequency<=3.:p.error("descent frequency must be in [1,3] Hz")
    if a.high_descent_speed is not None and (not a.h5_route or not .1<=a.high_descent_speed<=.4):p.error('high descent speed requires H5 and speed in [.1,.4]')
    if a.contact_retarget and not a.contact_torque:p.error("contact retarget requires torque-limited handoff")
    if a.contact_torque and not a.contact_handoff:p.error("contact torque requires contact handoff")
    if a.late_ascent_torque and not a.contact_torque:p.error("late ascent torque requires contact torque")
    if a.late_ascent_handoff and not (a.contact_torque and a.contact_retarget):p.error("late ascent handoff requires contact torque and retarget")
    if a.late_ascent_edge_only and not a.late_ascent_handoff:p.error("edge-only ascent requires late ascent handoff")
    if a.contact_handoff and not a.h5_route:p.error("contact handoff requires h5 route")
    if a.descent_block_side_inset and not a.h5_route:p.error('descent block side inset requires H5')
    if a.world_prediction_velocity and not a.contact_handoff:p.error('world prediction comparison requires contact handoff')
    if a.body_frame_foot_feedback and not a.contact_handoff:p.error('body-frame foot feedback requires contact handoff')
    if a.refresh_reach_target and not (a.body_reach_stage and a.coordinated_reach):p.error('target refresh requires coordinated body reach')
    if a.early_ascent_pitch and not a.contact_handoff:p.error('early ascent pitch requires contact handoff')
    if a.first_descent_handoff and not a.contact_handoff:p.error('first descent handoff requires contact handoff')
    if a.first_descent_edge_only and not a.first_descent_handoff:p.error('first descent edge-only requires first descent handoff')
    if a.forward_ground_north and not a.h5_route:p.error('forward ground north requires h5 route')
    if a.h5_route:a.second_climb=True
    if a.second_climb:a.platform_approach=True
    if a.platform_approach:a.platform_turn=True
    if a.descent_fix and not a.terrain_aware:p.error('--descent-fix requires --terrain-aware')
    if a.lane_recovery and not a.descent_fix:p.error('--lane-recovery requires --descent-fix')
    if a.landing_brake and not a.descent_fix:p.error('--landing-brake requires --descent-fix')
    if a.landing_contact!='off' and not a.descent_fix:p.error('--landing-contact requires --descent-fix')
    if a.platform_height and (not a.terrain_aware or a.descent_fix or a.block_height<=0):p.error('platform requires terrain-aware block mode without ground-descent options')
    if a.platform_turn and not a.platform_height:p.error('--platform-turn requires a platform')
    a.output.mkdir(parents=True,exist_ok=False)
    from lane_recovery import LaneRecovery
    recovery=LaneRecovery()
    from platform_turn import PlatformTurn
    turn=PlatformTurn()
    if a.platform_approach:
        from platform_approach import Approach
        turn=Approach()
    if a.second_climb:
        from second_climb import SecondClimb
        turn=SecondClimb()
    if a.h5_route:
        from full_route import FullRoute
        turn=FullRoute();turn.output=a.output
        if a.forward_ground_north:
            # Face the direction of travel on this ground-only transit segment.
            assert sum(name=='ground_north' for name,*_ in turn.route)==1
            turn.route=[(name,xy,(np.pi/2 if name=='ground_north' else heading),level,event,edges) for name,xy,heading,level,event,edges in turn.route]
        turn.placement_perturbations=trial.get('placements',{})
        turn.placement_physics=trial.get('placement_physics',{})
        turn.reverse_first_descent=a.reverse_first_descent
        if a.source_prefix:turn.enable_source_prefix()
        if a.reverse_high_descent:
            turn.route=[(name,xy,(-np.pi/2 if name in ('plane5_turn','plane5_return') else heading),level,event,edges) for name,xy,heading,level,event,edges in turn.route]
    go2=PinGo2Model();sim=MuJoCo_GO2_Model()
    if a.scene=='current':
        flat=ROOT/'go2_rl_gym/resources/robots/go2/flat.xml'
        if a.block_height>0:
            scene=ET.parse(flat).getroot()
            robot=ET.parse(flat.parent/'go2.xml')
            robot.getroot().find('compiler').set('meshdir',(flat.parent/'assets').as_posix())
            robot.write(a.output/'robot.xml',encoding='unicode')
            scene.find('include').set('file','robot.xml')
            block=ET.SubElement(scene.find('worldbody'),'body',name='test_block',pos=f'{1.2+a.block_dx} {a.block_dy} {a.block_height/2}')
            if a.source_prefix:block.set('pos',f'.6 .9 {a.block_height/2}')
            if a.movable:ET.SubElement(block,'freejoint',name='test_block_free')
            ET.SubElement(block,'geom',name='test_block_geom',type='box',size=f'.3 .3 {a.block_height/2}',mass=str(a.block_mass),friction=f'{a.block_friction} .005 .0001',rgba='.65 .35 .15 1')
            if a.platform_height:
                # Rigid transform of route P1: x'=old_y+1.6, y'=.9-old_x.
                platform=ET.SubElement(scene.find('worldbody'),'body',name='test_platform',pos=f'2.75 -1.05 {a.platform_height/2}')
                ET.SubElement(platform,'geom',name='test_platform_geom',type='box',size=f'1.25 1.55 {a.platform_height/2}',friction='1 .005 .0001',rgba='.45 .48 .52 1')
            if a.second_climb:
                block2=ET.SubElement(scene.find('worldbody'),'body',name='second_block',pos='-3 3 .075')
                ET.SubElement(block2,'freejoint',name='second_block_free')
                ET.SubElement(block2,'geom',name='second_block_geom',type='box',size='.3 .3 .075',mass=str(a.second_block_mass),friction=f'{a.block_friction} .005 .0001',rgba='.2 .45 .8 1')
                plane2=ET.SubElement(scene.find('worldbody'),'body',name='second_platform',pos='-.4 -1.7 .15')
                ET.SubElement(plane2,'geom',name='second_platform_geom',type='box',size='1 1.4 .15',friction='1 .005 .0001',rgba='.4 .5 .55 1')
            if a.h5_route:
                block2.set('pos','2.6 -.8 .375')
                for name,pos,size in [('plane5','-.2 -2.25 .45','.8 .85 .15'),('plane3','2.05 -2.2 .375','.45 .4 .075'),('plane4','3.55 -2.2 .525','.45 .4 .225')]:
                    body=ET.SubElement(scene.find('worldbody'),'body',name=name,pos=pos)
                    ET.SubElement(body,'geom',name=name+'_geom',type='box',size=size,friction='1 .005 .0001',rgba='.45 .48 .52 1')
                high=ET.SubElement(scene.find('worldbody'),'body',name='high_block',pos='.2 -2.7 .75')
                ET.SubElement(high,'freejoint',name='high_block_free')
                ET.SubElement(high,'geom',name='high_block_geom',type='box',size='.3 .3 .15',mass=str(a.high_block_mass),friction=f'{a.block_friction} .005 .0001',rgba='.8 .475 .655 1')
            h1.edit_scene(scene)
            scene_path=a.output/'scene.xml' ;ET.ElementTree(scene).write(scene_path,encoding='unicode')
            sim.model=mj.MjModel.from_xml_path(str(scene_path.resolve()))
        else:sim.model=mj.MjModel.from_xml_path(str(flat))
        sim.data=mj.MjData(sim.model)
    model,data=sim.model,sim.data
    if a.trial_spec:
        from placement_geometry import intersections,platforms_from_scene
        platforms=platforms_from_scene(a.output/'scene.xml')
        for index,delta in trial.get('placements',{}).items():
            if intersections(int(index),delta,platforms):raise ValueError('placement intersects static terrain')
    if trial.get('placement_physics'):
        from placement_physics import enable_block_contact_friction
        enable_block_contact_friction(model)
    # Geom masses let MuJoCo derive consistent box inertia at compilation.
    block_physics={}
    for name,requested in [('test_block',a.block_mass),('second_block',a.second_block_mass),('high_block',a.high_block_mass)]:
        bid=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,name)
        if bid<0:continue
        gid=model.geom(name+'_geom').id
        half=model.geom_size[gid].copy()
        expected=requested/3*np.array([half[1]**2+half[2]**2,half[0]**2+half[2]**2,half[0]**2+half[1]**2])
        assert np.isclose(model.body_mass[bid],requested),(name,'mass')
        assert np.allclose(model.body_inertia[bid],expected),(name,'inertia')
        block_physics[name]=dict(mass_kg=float(model.body_mass[bid]),inertia_kg_m2=model.body_inertia[bid].tolist(),expected_box_inertia_kg_m2=expected.tolist())
    (a.output/'block_physics.json').write_text(json.dumps(block_physics,indent=2))
    if a.arena_friction is not None:
        for g in range(model.ngeom):
            if (model.geom_contype[g] or model.geom_conaffinity[g]) and (a.friction_scope=='global' or model.geom(g).name in ('floor','test_block_geom','test_platform_geom','second_block_geom','second_platform_geom')):model.geom_friction[g,0]=a.arena_friction
    model.opt.timestep=.001
    q=go2.current_config.get_q().copy();q[:2]=0
    if a.scene=='upstream':q[0]=-5.  # Author's flat approach, before scene obstacles.
    else:q[2]=.30  # Start above the floor, without the author's initial foot overlap.
    if a.source_prefix:q[:2]=[-1.2,.9]
    delta=trial.get('start',[0.,0.,0.]);q[:2]+=delta[:2]
    if delta[2]:q[3:7]=[0.,0.,np.sin(np.deg2rad(delta[2])/2),np.cos(np.deg2rad(delta[2])/2)]
    h1.initialize_q(q)
    start_x=float(q[0])
    data.qpos[:19]=np.r_[q[:3],q[6],q[3:6],q[7:]]  # Initialization only.
    mj.mj_forward(model,data)
    def update_robot():
        qr=data.qpos[:19];vr=data.qvel[:18]
        rotation=data.xmat[1].reshape(3,3)
        go2.update_model(np.r_[qr[:3],qr[4:7],qr[3],qr[7:]],np.r_[rotation.T@vr[:3],vr[3:]])
        if a.complete_dynamics_bias:
            from dynamics_bias import complete_bias
            complete_bias(go2)
    if a.match_foot_centers:
        from foot_frames import align_foot_frames
        frame_changes=align_foot_frames(go2,model)
        (a.output/'foot_frame_alignment.json').write_text(json.dumps(frame_changes,indent=2))
        (a.output/'foot_frames.py').write_bytes((Path(__file__).parent/'foot_frames.py').read_bytes())
    h1.bind(model,data)
    update_robot()
    legctrl=LegController();traj=ComTraj(go2);gait=Gait(3.,.6)
    if a.match_foot_centers:align_foot_frames(traj.dummy_go2,model)
    if a.landing_contact!='off':
        from landing_contact import LandingController
        legctrl=LandingController(model,data)
    if a.terrain_aware:
        from terrain_gait import TerrainGait
        gait=TerrainGait(model,data,a.block_height)
        if a.platform_height:
            from platform_gait import PlatformGait
            gait=PlatformGait(model,data,a.block_height)
        if a.descent_fix:
            from terrain_descent import DescentGait
            gait=DescentGait(model,data,a.block_height)
    if a.platform_approach:
        from platform_approach import ApproachGait
        gait=ApproachGait(model,data,a.block_height)
    if a.second_climb:
        from second_climb import SecondGait
        gait=SecondGait(model,data,a.block_height)
    if a.h5_route:
        from full_route import FullGait
        gait=FullGait(model,data,a.block_height);gait.route_controller=turn
    if a.contact_handoff:
        from contact_handoff import ContactGait,ContactLegController
        gait=ContactGait(model,data,a.block_height);gait.route_controller=turn;gait.retarget=a.contact_retarget;gait.reach_relief=a.contact_reach_relief;gait.link_clearance=a.contact_link_clearance;legctrl=ContactLegController()
        gait.clearance_feedback=a.contact_clearance_feedback
        gait.rear_edge_swing=a.rear_edge_swing
        gait.rear_edge_landing=a.rear_edge_landing
        gait.descent_frequency=a.descent_frequency
        gait.slow_late_ascent=a.slow_late_ascent
        gait.late_ascent_handoff=a.late_ascent_handoff
        gait.late_ascent_edge_only=a.late_ascent_edge_only
        gait.late_ascent_low_arc=a.late_ascent_low_arc
        gait.first_descent_handoff=a.first_descent_handoff
        gait.first_descent_edge_only=a.first_descent_edge_only
        gait.descent_block_side_inset=a.descent_block_side_inset
        gait.consistent_held_support=a.consistent_held_support
        gait.touchdown_preload=a.touchdown_preload
        gait.coordinated_reach=a.coordinated_reach
        gait.world_prediction_velocity=a.world_prediction_velocity
        gait.body_frame_foot_feedback=a.body_frame_foot_feedback
        gait.refresh_reach_target=a.refresh_reach_target
        gait.early_ascent_pitch=a.early_ascent_pitch
        gait.body_reach_stage=a.body_reach_stage
        gait.body_reach_retry=a.body_reach_retry
        gait.advect_reach_reference=a.advect_reach_reference
        gait.body_reach_hold_only=a.body_reach_hold_only
        gait.anticipatory_descent=a.anticipatory_descent
        gait.clearance_body_transfer=a.clearance_body_transfer;gait.clearance_transfer_target=None
    h1.geometry_adapter(gait)
    mpc_dt=gait.gait_period/16
    mpc_decim=max(1,round(mpc_dt/.005))*5
    traj.generate_traj(go2,gait,0.,0.,0.,.27,0.,time_step=mpc_dt)
    import convex_mpc.centroidal_mpc as mpc_module
    mpc_module.OPTS['osqp']['max_iter']=a.solver_iterations
    mpc=CentroidalMPC(go2,traj);torque_mpc=None;motor_log=[]
    base=model.body('base_link' if a.scene=='upstream' else 'base').id
    aid=[model.actuator(f'{leg}_{joint}').id for leg in LEGS for joint in ('hip','thigh','calf')]
    limits=np.array(([23.7,23.7,45.43] if a.scene=='upstream' else [23.7,23.7,35.55])*4)
    if a.scene=='upstream':limits*=.9  # Author's example convention.
    feet={}
    for leg in LEGS:
        candidates=[g for g in range(model.ngeom) if model.geom_type[g]==mj.mjtGeom.mjGEOM_SPHERE and model.geom_contype[g] and model.body(model.geom_bodyid[g]).name.startswith(leg)]
        assert len(candidates)==1,(leg,candidates)
        feet[leg]=candidates[0]
    manifest=dict(scene=a.scene,speed=a.speed,duration=a.duration,policy_loaded=False,upstream_commit='1c63c6a762779887ab0431fd60db681dede6cb32',physics_hz=1000,control_hz=200,mpc_hz=50,gait_hz=3,duty=.6,torque_limits=limits.tolist(),simulation_mass=float(model.body_subtreemass[base]),controller_mass=float(go2.data.Ig.mass),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    manifest.update(mpc_hz=1000/mpc_decim,gait_hz=gait.gait_hz,duty=gait.gait_duty,terrain_aware=a.terrain_aware,solver_iterations=a.solver_iterations)
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (a.output/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2))
    (a.output/'trial_spec.json').write_text(json.dumps(trial,indent=2))
    (a.output/'initialization.json').write_text(json.dumps(dict(qpos=data.qpos.tolist(),stop_at=a.stop_at,initial_foot_center_z={k:float(data.geom_xpos[g,2]) for k,g in feet.items()}),indent=2))
    (a.output/'source.py').write_bytes(Path(__file__).read_bytes())
    if a.complete_dynamics_bias:(a.output/'dynamics_bias.py').write_bytes((Path(__file__).parent/'dynamics_bias.py').read_bytes())
    if a.world_prediction_velocity:(a.output/'prediction_velocity.py').write_bytes((Path(__file__).parent/'prediction_velocity.py').read_bytes())
    if a.body_frame_foot_feedback:(a.output/'foot_feedback.py').write_bytes((Path(__file__).parent/'foot_feedback.py').read_bytes())
    if a.integrate_com_reference!='off':(a.output/'com_reference.py').write_bytes((Path(__file__).parent/'com_reference.py').read_bytes())
    desired=[0. if a.viewer else a.speed];lock=threading.Lock()
    def key(k):
        with lock:
            if k in (87,119):desired[0]=a.speed
            elif k in (83,115,32):desired[0]=0.
    viewer=None;renderer=None;writer=None
    if a.viewer:
        from mujoco import viewer as mv
        viewer=mv.launch_passive(model,data,key_callback=key)
        viewer.cam.type=mj.mjtCamera.mjCAMERA_TRACKING;viewer.cam.trackbodyid=base
        viewer.cam.distance=2.;viewer.cam.azimuth=135;viewer.cam.elevation=-22
        print('W: forward; S/Space: zero forward velocity (trot in place)',flush=True)
    if a.video:
        import imageio.v2 as imageio
        renderer=mj.Renderer(model,480,640);writer=imageio.get_writer(a.output/'video.mp4',fps=30)
        cam=mj.MjvCamera();cam.distance=2.;cam.azimuth=135;cam.elevation=-22
    tilt_since=None;tilt_events=[]
    rows=[];failure=None;force=np.zeros(12);tau=np.zeros(12);max_base=0.;max_angles=np.zeros(2)
    applied_speed=0.
    next_frame=0.;wall_start=time.perf_counter();solve_times=[]
    block_id=model.geom('test_block_geom').id if a.block_height>0 else -1
    top_seen=set();events=[];clear_since=None;min_post_clear_margin=None
    platform_id=model.geom('test_platform_geom').id if a.platform_height else -1
    platform_seen=set();platform_since=None;platform_completed=False
    try:
        last_command_time=-mpc_decim*.001
        for step in range(round(a.duration/.001)):
            t=float(data.time)
            if step%5==0:
                update_robot()
                if a.descent_fix:gait.update_support(feet)
                if a.platform_approach:
                    gait.departed=turn.departed
                    if a.second_climb:gait.second=turn.second
                    gait.update_support(feet)
                    turn.ground_supported=all(v<.03 for v in gait.levels.values()) and data.qpos[2]<.36
                if a.landing_contact!='off':legctrl.update_contacts(feet)
                with lock:speed=desired[0]
                if a.slow_late_ascent and turn.phase=='plane3_climb':speed=min(speed,.2)
                if a.high_descent_speed is not None and turn.phase=='plane5_return':speed=min(speed,a.high_descent_speed)
                if not a.viewer and t<a.start_at:speed=0.
                if not a.viewer and a.stop_at is not None and t>=a.stop_at:speed=0.
                if a.landing_brake and gait.descending and clear_since is None:speed=min(speed,.3)
                applied_speed+=float(np.clip(speed-applied_speed,-.005,.005))  # 1 m/s^2 command slew.
                speed=applied_speed
                if step%mpc_decim==0 or (a.contact_handoff and gait.force_refresh_needed()) or (a.contact_retarget and gait.contact_active):
                    command_dt=(t-last_command_time) if (a.contact_handoff and gait.contact_active) else mpc_decim*.001;last_command_time=t
                    height=gait.body_height(data.qpos[0]) if a.terrain_aware else .27
                    recovered_support=clear_since is not None and t-clear_since>=.5
                    command=recovery.command(data,speed,recovered_support,command_dt) if a.lane_recovery else (speed,0.,0.)
                    if a.platform_turn:command=turn.command(data,platform_completed,speed,command_dt)
                    if a.contact_handoff and gait.engaged:
                        command=tuple(float(v)*gait.command_scale for v in command)
                    mpc_dt=gait.gait_period/16
                    if a.integrate_com_reference!='off':
                        from com_reference import advance
                        advance(traj,go2,gait,t,command,a.integrate_com_reference=='all' or turn.phase=='plane3_climb')
                    traj.generate_traj(go2,gait,t,command[0],command[1],height,command[2],time_step=mpc_dt)
                    if a.terrain_aware:traj.rpy_traj_world[1,:]=gait.body_pitch(data.qpos[0])
                    if a.contact_handoff:gait.stabilize_reference(traj,go2)
                    if a.landing_contact=='mask':
                        for j,k in enumerate(LEGS):
                            if legctrl.pending(k,gait):traj.contact_table[j,0]=0
                    if a.contact_reach_relief:gait.adjust_reach_reference(traj,go2)
                    if a.contact_retarget:gait.update_pending_prediction(traj,go2,mpc_dt)
                    if a.contact_handoff:gait.mask_unloaded(traj)
                    selected_mpc=mpc
                    if a.contact_torque and (gait.contact_active or (a.late_ascent_torque and turn.phase=='plane3_climb')):
                        if torque_mpc is None:
                            from torque_mpc import TorqueLimitedMPC
                            torque_mpc=TorqueLimitedMPC(go2,traj,limits)
                        selected_mpc=torque_mpc
                        torque_mpc.set_hold_braking(a.hold_braking and gait.blocked)
                    sol=selected_mpc.solve_QP(go2,traj,False)
                    if selected_mpc is torque_mpc and torque_mpc is not None:
                        torque_mpc.audit[-1].update(time=t,phase=turn.phase,blocked=gait.blocked)
                    w=sol['x'].full().flatten();force=w[12*traj.N:].reshape((12,traj.N),order='F')[:,0]
                    solve_times.append(float(selected_mpc.solve_time))
                if a.contact_handoff:gait.record_force(force,go2)
                tau=np.concatenate([legctrl.compute_leg_torque(k,go2,gait,force[3*j:3*j+3],t).tau for j,k in enumerate(LEGS)])
                if not np.isfinite(tau).all():failure='nonfinite_torque';break
                if a.contact_handoff and (gait.contact_active or turn.phase in a.audit_phase):
                    motor_log.append(dict(time=t,raw=tau.tolist(),limits=limits.tolist(),stance=gait.compute_current_mask(t).ravel().tolist(),loaded=gait.loaded.copy()))
                if turn.phase in a.audit_phase:
                    phase_control_audit.append(dict(time=t,phase=turn.phase,qpos=data.qpos.tolist(),qvel=data.qvel.tolist(),force=force.tolist(),raw_torque=tau.tolist(),reference=traj.pos_traj_world[:,0].tolist(),reference_rpy=traj.rpy_traj_world[:,0].tolist(),solver_status=str(selected_mpc.solver.stats().get('return_status')),stance=gait.compute_current_mask(t).ravel().tolist()))
                data.ctrl[aid]=np.clip(tau,-limits,limits)
            mj.mj_step(model,data)
            loads={k:0. for k in LEGS};bad=0.;top_loads={k:0. for k in LEGS}
            platform_loads={k:0. for k in LEGS}
            slips={k:0. for k in LEGS};ratios={k:0. for k in LEGS}
            for ci in range(data.ncon):
                con=data.contact[ci]
                if con.efc_address<0:continue
                f=np.zeros(6);mj.mj_contactForce(model,data,ci,f)
                gs=(int(con.geom1),int(con.geom2))
                if a.contact_handoff and (gait.contact_active or turn.phase in a.audit_phase) and step%5==0:
                    collision_audit.append(dict(time=float(data.time),phase=turn.phase,geom_ids=list(gs),geoms=[model.geom(g).name for g in gs],bodies=[model.body(model.geom_bodyid[g]).name for g in gs],position=con.pos.tolist(),frame=con.frame.tolist(),distance=float(con.dist),force=f.tolist(),friction=con.friction.tolist()))
                if base in (int(model.geom_bodyid[gs[0]]),int(model.geom_bodyid[gs[1]])):
                    bad=max(bad,abs(f[0]))
                    if abs(f[0])>1 and not (a.output/'first_base_contact.json').exists():
                        (a.output/'first_base_contact.json').write_text(json.dumps(dict(time=float(data.time),geoms=[model.geom(g).name for g in gs],bodies=[model.body(model.geom_bodyid[g]).name for g in gs],position=con.pos.tolist(),force=f.tolist(),qpos=data.qpos.tolist(),qvel=data.qvel.tolist()),indent=2))
                for k,g in feet.items():
                    if g in gs:loads[k]+=max(0.,float(f[0]))
                    if g in gs and platform_id in gs and platform_id>=0 and abs(con.pos[2]-a.platform_height)<.008 and f[0]>1:
                        platform_loads[k]+=float(f[0])
                        if k not in platform_seen:
                            platform_seen.add(k);events.append(dict(event='first_platform_top_contact',leg=k,time=float(data.time)))
                    if step%5==0 and g in gs and f[0]>5 and abs(con.frame[2])>.7:
                        velocities=[]
                        for geom in gs:
                            jp=np.zeros((3,model.nv));jr=np.zeros((3,model.nv))
                            mj.mj_jac(model,data,jp,jr,con.pos,int(model.geom_bodyid[geom]))
                            velocities.append(jp@data.qvel)
                        rel=velocities[0]-velocities[1];normal=con.frame[:3]
                        slips[k]=max(slips[k],float(np.linalg.norm(rel-normal*np.dot(normal,rel))))
                        ratios[k]=max(ratios[k],float(np.linalg.norm(f[1:3])/f[0]))
                    if g in gs and block_id in gs:
                        body=model.geom_bodyid[block_id];rot=data.xmat[body].reshape(3,3)
                        local=rot.T@(con.pos-data.xpos[body])
                        if abs(local[2]-a.block_height/2)<.008 and f[0]>1:
                            top_loads[k]+=float(f[0])
                            if k not in top_seen:
                                top_seen.add(k);events.append(dict(event='first_top_contact',leg=k,time=float(data.time)))
            if a.second_climb:turn.observe(model,data,feet)
            quat=data.qpos[3:7];w,x,y,z=quat
            roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y));pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1))
            max_angles=np.maximum(max_angles,np.abs([roll,pitch]));max_base=max(max_base,bad)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():failure='nonfinite_state'
            elif data.qpos[2]<.16 or max(abs(roll),abs(pitch))>np.deg2rad(60 if a.recover_transient_tilt else 40):failure='fall'
            elif data.time>.05 and bad>1.:failure='base_contact'
            if a.recover_transient_tilt:
                angle=max(abs(roll),abs(pitch))
                if tilt_since is None and angle>np.deg2rad(40):
                    tilt_since=float(data.time);tilt_events.append(dict(event='tilt_grace_start',time=float(data.time),angle_deg=float(np.rad2deg(angle))))
                if tilt_since is not None:
                    if angle<np.deg2rad(25):
                        tilt_events.append(dict(event='tilt_recovered',time=float(data.time),duration=float(data.time)-tilt_since));tilt_since=None
                    elif data.time-tilt_since>1:failure=failure or 'tilt_not_recovered_within_1s'
            if a.block_height>0:
                block_body=model.geom_bodyid[block_id]
                block_rear=float(data.geom_xpos[block_id,0]+np.abs(data.geom_xmat[block_id].reshape(3,3)[0])@model.geom_size[block_id])
                margin=min(float(data.geom_xpos[g,0])-block_rear for g in feet.values())
                clear=margin>.1 and all(loads[k]>1 for k in feet)
                if clear and clear_since is None:clear_since=float(data.time)
                if clear_since is not None:min_post_clear_margin=margin if min_post_clear_margin is None else min(min_post_clear_margin,margin)
            if a.platform_height:
                edge,end,left,right,_=gait.platform_bounds()
                inside=all(edge+.05<data.geom_xpos[g,0]<end-.05 and left+.05<data.geom_xpos[g,1]<right-.05 for g in feet.values())
                if inside and all(v>1 for v in platform_loads.values()) and platform_since is None:platform_since=float(data.time)
                if platform_since is not None and not inside and not (a.platform_approach and turn.departed):failure=failure or 'platform_exit'
                if a.platform_turn and turn.failure:failure=failure or turn.failure
                if platform_since is not None and clear_since is not None and data.time-max(platform_since,clear_since)>=2 and data.qpos[0]>=edge+.9 and len(top_seen)==4:platform_completed=True
            if step%5==0:
                mask=gait.compute_current_mask(t).ravel()
                rows.append(dict(time=float(data.time),x=float(data.qpos[0]),y=float(data.qpos[1]),z=float(data.qpos[2]),vx=float(data.qvel[0]),command_vx=speed,roll=float(roll),pitch=float(pitch),base_contact=bad,torque=float(np.max(np.abs(data.ctrl))),**{k+'_load':loads[k] for k in LEGS},**{k+'_top_load':top_loads[k] for k in LEGS},**{k+'_stance':int(mask[i]) for i,k in enumerate(LEGS)},**{k+'_'+axis:float(data.geom_xpos[g,j]) for k,g in feet.items() for j,axis in enumerate(('x','y','z'))}))
                rows[-1].update(yaw=float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))),vy=float(data.qvel[1]),cmd_vy=float(command[1]),cmd_wz=float(command[2]),**{k+'_slip':slips[k] for k in LEGS},**{k+'_friction_ratio':ratios[k] for k in LEGS})
                if block_id>=0:
                    rows[-1].update({f'block_{axis}':float(data.xpos[block_body,j]) for j,axis in enumerate(('x','y','z'))})
                    rows[-1].update(block_rear=block_rear,foot_rear_margin=margin)
                if platform_id>=0:rows[-1].update({k+'_platform_load':platform_loads[k] for k in LEGS})
                if a.platform_turn:
                    rows[-1].update(turn_phase=turn.phase,platform_edge_margin=min(min(data.geom_xpos[g,0]-edge,end-data.geom_xpos[g,0],data.geom_xpos[g,1]-left,right-data.geom_xpos[g,1]) for g in feet.values()))
            if writer and data.time>=next_frame:
                cam.lookat[:]=data.qpos[:3];renderer.update_scene(data,camera=cam);writer.append_data(renderer.render());next_frame+=1/30
            if viewer:
                if not viewer.is_running():break
                if step%16==0:viewer.sync()
                time.sleep(max(0.,data.time-(time.perf_counter()-wall_start)))
            if h1.observe(model,data,roll,pitch,turn,platform_completed):break
            if failure:break
            if platform_completed and (not a.platform_turn or turn.done):break
    except RuntimeError as exc:
        failure='controller_runtime_error'
        (a.output/'error.txt').write_text(str(exc))
        (a.output/'solver_stats.json').write_text(json.dumps(mpc.solver.stats(),default=str,indent=2))
    finally:
        if viewer:viewer.close()
        if writer:writer.close();renderer.close()
        if rows:
            with (a.output/'samples.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        if a.contact_torque:(a.output/'torque_mpc.py').write_bytes((Path(__file__).parent/'torque_mpc.py').read_bytes())
        if a.contact_handoff:
            if a.coordinated_reach:(a.output/'body_reach.py').write_bytes((Path(__file__).parent/'body_reach.py').read_bytes())
            if a.rear_edge_swing:(a.output/'rear_edge_swing.py').write_bytes((Path(__file__).parent/'rear_edge_swing.py').read_bytes())
            if a.contact_clearance_feedback:(a.output/'clearance_feedback.py').write_bytes((Path(__file__).parent/'clearance_feedback.py').read_bytes())
            (a.output/'collision_audit.json').write_text(json.dumps(collision_audit))
            (a.output/'phase_control_audit.json').write_text(json.dumps(phase_control_audit))
            np.savez(a.output/'terminal_state.npz',qpos=data.qpos,qvel=data.qvel,ctrl=data.ctrl,qacc_warmstart=data.qacc_warmstart,time=data.time)
            (a.output/'motor_log.json').write_text(json.dumps(motor_log,indent=2))
            if torque_mpc is not None:(a.output/'solver_audit.json').write_text(json.dumps(torque_mpc.audit,indent=2))
            (a.output/'contact_handoff.py').write_bytes((Path(__file__).parent/'contact_handoff.py').read_bytes())
            (a.output/'handoff.json').write_text(json.dumps(dict(events=gait.events,log=gait.gate_log,forces=gait.force_log,hold=gait.hold_log,reach=gait.reach_log,landing=legctrl.events),indent=2))
        (a.output/'tilt_events.json').write_text(json.dumps(tilt_events,indent=2))
        if a.terrain_aware:
            (a.output/'foot_plans.json').write_text(json.dumps(gait.plans,indent=2))
            (a.output/'terrain_gait.py').write_bytes((Path(__file__).parent/'terrain_gait.py').read_bytes())
            if a.platform_height:(a.output/'platform_gait.py').write_bytes((Path(__file__).parent/'platform_gait.py').read_bytes())
            if a.platform_turn:
                (a.output/'platform_turn.py').write_bytes((Path(__file__).parent/'platform_turn.py').read_bytes())
                (a.output/'turn.json').write_text(json.dumps(dict(done=turn.done,failure=turn.failure,events=turn.events,log=turn.log),indent=2))
            if a.platform_approach:
                if a.h5_route:
                    (a.output/'full_route.py').write_bytes((Path(__file__).parent/'full_route.py').read_bytes())
                    (a.output/'full_route.json').write_text(json.dumps(dict(placements=turn.placements,carried=turn.carried,seen={str(k):sorted(v) for k,v in turn.seen.items()},contact_log=turn.contact_log),indent=2))
                if a.second_climb:(a.output/'second_climb.py').write_bytes((Path(__file__).parent/'second_climb.py').read_bytes())
                (a.output/'platform_approach.py').write_bytes((Path(__file__).parent/'platform_approach.py').read_bytes())
                (a.output/'reference_log.json').write_text(json.dumps(gait.reference_log,indent=2))
            if a.descent_fix:(a.output/'terrain_descent.py').write_bytes((Path(__file__).parent/'terrain_descent.py').read_bytes())
            if a.descent_fix:(a.output/'reference_log.json').write_text(json.dumps(gait.reference_log,indent=2))
            if a.lane_recovery:(a.output/'lane_recovery.py').write_bytes((Path(__file__).parent/'lane_recovery.py').read_bytes())
            if a.landing_contact!='off':
                (a.output/'landing_contact.py').write_bytes((Path(__file__).parent/'landing_contact.py').read_bytes())
                (a.output/'landing_events.json').write_text(json.dumps(legctrl.events,indent=2))
    finished=platform_completed if a.platform_height else float(data.time)>=a.duration-.001
    if a.platform_turn:finished=platform_completed and turn.done
    if a.platform_turn and failure is None and not turn.done:failure='incomplete_platform_turn'
    if a.platform_height and failure is None and not platform_completed:failure='incomplete_platform_traversal'
    if a.block_height>0 and failure is None and (len(top_seen)<4 or clear_since is None or data.time-clear_since<2):failure='incomplete_obstacle_crossing'
    if a.block_height>0 and not a.platform_approach and failure is None and min_post_clear_margin<=0:failure='returned_to_obstacle'
    commanded_duration=min(a.duration,a.stop_at) if a.stop_at is not None else a.duration
    if not a.viewer and not a.platform_turn and failure is None and data.qpos[0]-start_x<.5*a.speed*commanded_duration:
        failure='insufficient_forward_progress'
    summary=dict(status='pass' if failure is None and finished else 'fail' if failure else 'stopped',failure=failure,time=float(data.time),position=data.qpos[:3].tolist(),forward_displacement=float(data.qpos[0]-start_x),max_roll_pitch_deg=np.rad2deg(max_angles).tolist(),max_base_contact_N=max_base,policy_loaded=False,scope='flat trot only; no climbing or robustness validation')
    if a.block_height>0:summary['scope']='single isolated block; no platform, H5/H6, or robustness validation'
    if a.platform_height:summary['scope']='straight ground/block/platform transition only; no full route or placement robustness'
    if a.platform_turn:summary['scope']='ground/block/platform then clockwise half-turn and 40cm return; no second obstacle or full route'
    if a.platform_approach:summary['scope']='P1 ascent, platform turn, descent and ground staging only; second block and transport not yet integrated; no H5/H6 or robustness claim'
    if a.second_climb:summary['scope']='continuous first platform, return/descent/recovery, second movable block and second platform with abstract staged placement; no physical carry or H5/H6'
    if a.h5_route:summary['scope']='five-placement route candidate with capacity-one abstract transport; initial P1 preplaced, original source approach omitted; success only if all five traversals and final plane4 complete'
    if a.source_prefix:summary['scope']='five-placement route with original source start, pickup and abstract capacity-one transport; nominal execution only, robustness unverified'
    summary=h1.finalize(summary,model,data)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
    (a.output/'obstacle.json').write_text(json.dumps(dict(height=a.block_height,movable=a.movable,top_feet=sorted(top_seen),first_clear_time=clear_since,min_post_clear_margin=min_post_clear_margin,events=events,final_block_pose=data.xpos[model.geom_bodyid[block_id]].tolist() if block_id>=0 else None),indent=2))
    if a.platform_height:(a.output/'platform.json').write_text(json.dumps(dict(height=a.platform_height,top_feet=sorted(platform_seen),first_all_loaded_inside=platform_since,completed=platform_completed,criterion='All four feet loaded on platform inside5cm margins once; stay inside2s; base >=90cm beyond front; no fall/base contact; all feet previously on block'),indent=2))

if __name__=='__main__':main()
