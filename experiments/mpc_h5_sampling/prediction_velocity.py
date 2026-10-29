"""World-frame velocity drift for MPC's future touchdown approximation."""
import numpy as np

def touchdown_world(gait,robot,leg):
    base=robot.current_config.base_pos
    hip=np.array([base[0],base[1],0.])+robot.R_z@robot.get_hip_offset(leg)
    horizon=(gait.swing_time+.5*gait.stance_time)/2.
    world_velocity=robot.R_body_to_world@robot.current_config.base_vel
    nominal=np.array([hip[0],hip[1],.02])
    drift=np.array([world_velocity[0]*horizon,world_velocity[1]*horizon,0.])
    angle=robot.yaw_rate_des_world*horizon;arm=nominal[:2]-base[:2]
    return nominal+drift+np.array([-angle*arm[1],angle*arm[0],0.])
