"""Keep forward/lateral foothold feedback aligned with robot heading."""
import numpy as np

def swing_plan(gait,robot,leg):
    base=robot.current_config.base_pos;R=robot.R_z
    hip=np.array([base[0],base[1],0.])+R@robot.get_hip_offset(leg)
    T=gait.swing_time+.5*gait.stance_time;horizon=T/2.
    desired_velocity=np.array([robot.x_vel_des_world,robot.y_vel_des_world,0.])
    position_error=robot.pos_com_world-np.array([robot.x_pos_des_world,robot.y_pos_des_world,robot.pos_com_world[2]])
    velocity_error=robot.vel_com_world-desired_velocity
    correction=R@(np.array([.1,.05,0.])*(R.T@position_error)+np.array([.4*T,.2*T,0.])*(R.T@velocity_error))
    angle=robot.yaw_rate_des_world*horizon;arm=hip[:2]-base[:2]
    target=np.array([hip[0],hip[1],.02])+desired_velocity*horizon+correction+np.array([-angle*arm[1],angle*arm[0],0.])
    start=robot.get_single_foot_state_in_world(leg)[0]
    return gait.make_swing_trajectory(start,target,gait.swing_time,.1),target
