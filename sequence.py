"""
Sequence: drop-teleport block2, line up in front of it, climb straight onto
it, walk onto plane1, turn around to -Y, drop-teleport block1, walk onto
block1, teleport block2 onto plane2, turn left on block1, and keep climbing
forward. Block1 is left free after teleport, so it falls under physics while
the robot turns around.

The outer loop only generates velocity commands for the existing policy:
cmd = [vx_body, vy_body, wz]. It does not directly control joints or teleport
the robot after initialization.
"""

import argparse
import os
import sys
import time as time_module
from dataclasses import dataclass, replace

import mujoco
import mujoco.viewer
import numpy as np

GO2_RL_GYM_ROOT = os.path.join(os.path.dirname(__file__), "go2_rl_gym")
sys.path.insert(0, GO2_RL_GYM_ROOT)
from Go2RLController import create_go2_controller

SIM_DT = 0.002

BLOCK2_SPAWN_CENTER = np.array([0.0, -1.0], dtype=float)
BLOCK2_TELEPORT_CENTER = np.array([0.9, -0.4], dtype=float)
BLOCK2_HALF_SIZE = 0.4
BLOCK2_CENTER_Z = 0.045
BLOCK2_TOP_Z = 0.09
BLOCK2_FRONT_EDGE_Y = BLOCK2_TELEPORT_CENTER[1] - BLOCK2_HALF_SIZE
BLOCK2_REAR_EDGE_Y = BLOCK2_TELEPORT_CENTER[1] + BLOCK2_HALF_SIZE
ON_BLOCK_MIN_BODY_Z = 0.30
ON_BLOCK_CORRIDOR_HALF_WIDTH = 0.75
PLANE1_CENTER = np.array([2.0, 1.2], dtype=float)
PLANE1_HALF_SIZE = np.array([1.5, 1.2], dtype=float)
PLANE1_FRONT_EDGE_Y = PLANE1_CENTER[1] - PLANE1_HALF_SIZE[1]
PLANE1_TOP_Z = 0.18
ON_PLANE1_MIN_BODY_Z = 0.40
PLANE3_CENTER = np.array([3.1, 0.4], dtype=float)
PLANE3_HALF_SIZE = np.array([0.4, 0.4], dtype=float)
PLANE3_LEFT_EDGE_X = PLANE3_CENTER[0] - PLANE3_HALF_SIZE[0]
ON_PLANE3_MIN_BODY_Z = 0.50
PLANE4_CENTER = np.array([3.1, 2.0], dtype=float)
PLANE4_HALF_SIZE = np.array([0.4, 0.4], dtype=float)
PLANE4_FRONT_EDGE_Y = PLANE4_CENTER[1] - PLANE4_HALF_SIZE[1]
ON_PLANE4_MIN_BODY_Z = 0.66
PLANE2_CENTER = np.array([2.65, -2.0], dtype=float)
PLANE2_HALF_SIZE = np.array([1.35, 1.0], dtype=float)
ON_PLANE2_MIN_BODY_Z = 0.42
PLANE5_CENTER = np.array([3.2, -1.8], dtype=float)
PLANE5_HALF_SIZE = np.array([0.8, 0.8], dtype=float)
PLANE5_LEFT_EDGE_X = PLANE5_CENTER[0] - PLANE5_HALF_SIZE[0]
ON_PLANE5_MIN_BODY_Z = 0.58
BLOCK2_PLANE2_TELEPORT_POS = np.array([2.0, -2.1, 0.225], dtype=float)
BLOCK3_HALF_HEIGHT = 0.09
BLOCK3_GROUND_TELEPORT_POS = np.array([-1.0, -2.0, 0.09], dtype=float)
BLOCK3_PLANE1_TELEPORT_POS = np.array([3.1, 1.2, PLANE1_TOP_Z + BLOCK3_HALF_HEIGHT], dtype=float)
BLOCK1_TELEPORT_CENTER = np.array([0.9, -2.0], dtype=float)
BLOCK1_HALF_SIZE = 0.4
BLOCK1_HALF_HEIGHT = 0.045
BLOCK1_GROUND_TELEPORT_CENTER = np.array([0.1, 1.1], dtype=float)
BLOCK1_CENTER_Z = 0.225
BLOCK1_TOP_Z = 0.271
ON_BLOCK1_MIN_BODY_CLEARANCE = 0.26
ON_BLOCK1_CORRIDOR_HALF_WIDTH = 0.75


@dataclass(frozen=True)
class SequenceConfig:
    approach_speed: float = 1.0
    approach_gap: float = 0.65
    approach_tolerance: float = 0.12
    approach_y_tolerance: float = 0.06
    # Brittle but tested: 0.25 climbs, 0.24 can fail.
    approach_x_tolerance: float = 0.25
    climb_speed: float = 1.0
    plane1_speed: float = 1.0
    plane1_vy: float = 0.0
    plane1_goal_offset: float = 0.80
    plane1_deep_walk_time: float = 0.40
    plane1_turn_vx: float = 0.10
    plane1_turn_speed: float = 1.8
    plane1_return_after_turn: bool = False
    plane1_return_y_offset: float = 0.35
    plane1_return_speed: float = 0.65
    plane1_return_x_tolerance: float = 0.08
    plane1_return_y_tolerance: float = 0.12
    plane1_return_timeout: float = 5.0
    plane1_return_align_yaw: bool = False
    plane1_return_align_vx: float = 0.0
    plane1_return_align_speed: float = 5.0
    plane1_return_align_timeout: float = 4.0
    block1_speed: float = 1.0
    block1_goal_offset: float = 0.28
    block1_drop_z: float = 0.65
    block1_turn_direction: float = -1.0
    after_block1_turn_yaw_deg: float = 0.0
    after_block1_turn_direction: float = 1.0
    after_block1_turn_vx: float = 0.08
    after_block1_turn_speed: float = 2.0
    after_block1_turn_tolerance: float = 3.0
    after_block1_exit_zero_wz: bool = False
    after_block1_climb_time: float = 8.0
    after_block1_climb_speed: float = 1.5
    plane2_goal_offset: float = 0.35
    plane2_continue_time: float = 6.0
    plane2_continue_speed: float = 0.5
    plane5_goal_offset: float = 0.30
    plane5_entry_y: float = -1.8
    plane5_entry_target_extra_x: float = 0.10
    plane5_post_reach_time: float = 0.0
    plane5_turn_yaw_deg: float = 180.0
    plane5_turn_direction: float = 1.0
    plane5_turn_vx: float = 0.0
    plane5_turn_speed: float = 5.0
    plane5_turn_tolerance: float = 1.0
    plane5_turn_timeout: float = 6.0
    plane5_return_speed: float = 0.60
    plane5_return_use_recorded_entry: bool = True
    plane5_return_x: float = 2.85
    plane5_return_y: float = -2.10
    plane5_return_x_tolerance: float = 0.10
    plane5_return_y_tolerance: float = 0.12
    plane5_return_timeout: float = 5.0
    plane5_descend_speed: float = 1.0
    plane5_descend_timeout: float = 5.0
    plane5_descend_stop_on_goal: bool = True
    plane5_descend_use_xy_target: bool = False
    plane5_descend_target_x: float = -3.0
    plane5_descend_target_y: float = -2.10
    ground_turn_after_descend: bool = False
    ground_turn_x: float = 0.10
    ground_turn_max_body_z: float = 0.36
    ground_turn_yaw_deg: float = 90.0
    ground_turn_direction: float = -1.0
    ground_turn_vx: float = 0.0
    ground_turn_speed: float = 5.0
    ground_turn_tolerance: float = 1.0
    ground_turn_timeout: float = 6.0
    ground_block1_center_x: float = 0.10
    ground_block1_center_y: float = 1.10
    ground_forward_speed: float = 1.0
    ground_forward_time: float = 5.0
    ground_block1_goal_offset: float = 0.28
    ground_block1_min_body_z: float = 0.35
    ground_after_block1_turn_yaw_deg: float = 0.0
    ground_after_block1_turn_direction: float = -1.0
    ground_after_block1_turn_vx: float = 0.0
    ground_after_block1_turn_speed: float = 5.0
    ground_after_block1_turn_tolerance: float = 1.0
    ground_after_block1_turn_timeout: float = 6.0
    ground_after_block1_climb_speed: float = 1.0
    ground_after_block1_climb_time: float = 6.0
    ground_after_block1_plane1_goal_offset: float = 0.35
    ground_after_block1_plane1_extra_offset: float = 0.0
    ground_turn_teleport_block3: bool = False
    plane1_to_plane3_lane_x: float = 1.30
    plane1_to_plane3_lane_y: float = 0.40
    plane1_to_plane3_lane_speed: float = 0.65
    plane1_to_plane3_lane_yaw_deg: float = 0.0
    plane1_to_plane3_lane_yaw_kp: float = 0.35
    plane1_to_plane3_lane_wz_limit: float = 0.45
    plane1_to_plane3_lane_yaw_tolerance: float = 5.0
    plane1_to_plane3_lane_x_tolerance: float = 0.10
    plane1_to_plane3_lane_y_tolerance: float = 0.06
    plane1_to_plane3_lane_timeout: float = 5.0
    plane3_climb_speed: float = 1.0
    plane3_climb_timeout: float = 6.0
    plane3_goal_offset: float = 0.20
    plane3_turn_yaw_deg: float = 90.0
    plane3_turn_direction: float = 1.0
    plane3_turn_vx: float = 0.0
    plane3_turn_speed: float = 5.0
    plane3_turn_tolerance: float = 1.0
    plane3_turn_timeout: float = 6.0
    plane4_climb_speed: float = 1.0
    plane4_climb_timeout: float = 6.0
    plane4_goal_offset: float = 0.18
    plane4_centerline_x: float = 3.10
    plane4_lateral_kp: float = 0.9
    plane4_lateral_limit: float = 0.35
    plane4_yaw_deg: float = 90.0
    plane4_yaw_kp: float = 0.8
    plane4_wz_limit: float = 0.60
    plane4_final_drive_speed: float = 0.60
    plane4_final_drive_time: float = 0.35
    align_turn_vx: float = 0.45
    align_turn_speed: float = 1.2
    align_exit_transition: float = 0.20
    pre_climb_exit_transition: float = 0.20
    pre_climb_turn_vx: float = 0.45
    pre_climb_turn_speed: float = 1.2
    pre_climb_turn_timeout: float = 5.0
    pre_climb_skip_yaw_deg: float = 0.0
    pre_climb_abort_margin: float = 0.10
    turn_tolerance: float = 3.0
    face_yaw_deg: float = 90.0
    block1_face_yaw_deg: float = -90.0
    block1_turn_stop_yaw_deg: float = -84.0
    teleport_drop_z: float = 0.55
    teleport_visual_drop_extra_z: float = 0.0
    initial_block2_visual_drop_extra_z: float = 0.0
    block1_plane1_visual_drop_extra_z: float = 0.0
    block2_plane2_visual_drop_extra_z: float = 0.0
    drop_settle_time: float = 0.85
    drop_wait_vx: float = 1.0
    drop_settle_speed: float = 0.08
    drop_settle_z_tolerance: float = 0.012
    approach_timeout: float = 5.0
    climb_timeout: float = 6.0
    turn_timeout: float = 5.0
    plane1_timeout: float = 6.0
    block1_timeout: float = 8.0
    centerline_approach: bool = False
    centerline_lateral_kp: float = 0.8
    centerline_lateral_limit: float = 0.45
    centerline_yaw_kp: float = 0.8
    centerline_wz_limit: float = 0.55


CFG = SequenceConfig()


def select_sequence_config(base_cfg, policy_name, profile):
    if profile == "auto":
        profile = "robotlab" if "robotlab" in policy_name.lower() or "v3.3" in policy_name.lower() else "default"

    if profile == "default":
        return base_cfg, profile
    if profile == "robotlab":
        return replace(
            base_cfg,
            approach_gap=0.75,
            approach_speed=0.8,
            approach_tolerance=0.06,
            approach_y_tolerance=0.08,
            approach_x_tolerance=0.08,
            approach_timeout=8.0,
            align_turn_vx=0.15,
            align_turn_speed=0.70,
            align_exit_transition=0.35,
            pre_climb_exit_transition=0.65,
            pre_climb_turn_vx=0.03,
            pre_climb_turn_speed=0.45,
            pre_climb_turn_timeout=1.8,
            pre_climb_skip_yaw_deg=180.0,
            pre_climb_abort_margin=0.35,
            plane1_turn_vx=0.10,
            plane1_turn_speed=5.00,
            plane1_return_after_turn=True,
            plane1_return_y_offset=0.35,
            plane1_return_speed=0.65,
            plane1_return_x_tolerance=0.08,
            plane1_return_y_tolerance=0.12,
            plane1_return_timeout=5.0,
            plane1_return_align_yaw=True,
            plane1_return_align_vx=0.0,
            plane1_return_align_speed=5.0,
            plane1_return_align_timeout=4.0,
            after_block1_turn_vx=0.0,
            after_block1_turn_speed=5.0,
            after_block1_turn_tolerance=1.0,
            after_block1_exit_zero_wz=True,
            plane5_goal_offset=0.45,
            plane5_entry_y=-1.8,
            plane5_entry_target_extra_x=0.15,
            plane5_post_reach_time=0.20,
            plane5_turn_yaw_deg=180.0,
            plane5_turn_direction=1.0,
            plane5_turn_vx=0.0,
            plane5_turn_speed=5.0,
            plane5_turn_tolerance=1.0,
            plane5_turn_timeout=6.0,
            plane5_return_speed=0.60,
            plane5_return_use_recorded_entry=False,
            plane5_return_x=2.85,
            plane5_return_y=-2.10,
            plane5_return_x_tolerance=0.05,
            plane5_return_y_tolerance=0.04,
            plane5_return_timeout=5.0,
            plane5_descend_speed=1.0,
            plane5_descend_timeout=5.0,
            plane5_descend_stop_on_goal=False,
            plane5_descend_use_xy_target=True,
            plane5_descend_target_x=-3.0,
            plane5_descend_target_y=-2.10,
            ground_turn_after_descend=True,
            ground_turn_x=0.3,
            ground_turn_max_body_z=0.36,
            ground_turn_yaw_deg=90.0,
            ground_turn_direction=-1.0,
            ground_turn_vx=0.0,
            ground_turn_speed=5.0,
            ground_turn_tolerance=1.0,
            ground_turn_timeout=6.0,
            ground_block1_center_x=0.10,
            ground_block1_center_y=1.10,
            ground_forward_speed=1.0,
            ground_forward_time=5.0,
            ground_block1_goal_offset=0.05,
            ground_block1_min_body_z=0.30,
            ground_after_block1_turn_yaw_deg=0.0,
            ground_after_block1_turn_direction=-1.0,
            ground_after_block1_turn_vx=-0.06,
            ground_after_block1_turn_speed=5.0,
            ground_after_block1_turn_tolerance=1.0,
            ground_after_block1_turn_timeout=6.0,
            ground_after_block1_climb_speed=1.0,
            ground_after_block1_climb_time=6.0,
            ground_after_block1_plane1_goal_offset=0.35,
            ground_after_block1_plane1_extra_offset=0.20,
            ground_turn_teleport_block3=True,
            plane1_to_plane3_lane_x=1.30,
            plane1_to_plane3_lane_y=0.35,
            plane1_to_plane3_lane_speed=0.65,
            plane1_to_plane3_lane_yaw_deg=0.0,
            plane1_to_plane3_lane_yaw_kp=0.80,
            plane1_to_plane3_lane_wz_limit=0.60,
            plane1_to_plane3_lane_yaw_tolerance=6.0,
            plane1_to_plane3_lane_x_tolerance=0.10,
            plane1_to_plane3_lane_y_tolerance=0.06,
            plane1_to_plane3_lane_timeout=5.0,
            plane3_climb_speed=1.0,
            plane3_climb_timeout=6.0,
            plane3_goal_offset=0.20,
            plane3_turn_yaw_deg=90.0,
            plane3_turn_direction=1.0,
            plane3_turn_vx=0.0,
            plane3_turn_speed=5.0,
            plane3_turn_tolerance=1.0,
            plane3_turn_timeout=6.0,
            plane4_climb_speed=1.0,
            plane4_climb_timeout=6.0,
            plane4_goal_offset=0.18,
            plane4_centerline_x=3.10,
            plane4_lateral_kp=1.0,
            plane4_lateral_limit=0.35,
            plane4_yaw_deg=90.0,
            plane4_yaw_kp=0.90,
            plane4_wz_limit=0.60,
            plane4_final_drive_speed=0.60,
            plane4_final_drive_time=0.35,
            turn_tolerance=4.0,
            turn_timeout=10.0,
            teleport_visual_drop_extra_z=0.08,
            initial_block2_visual_drop_extra_z=0.0,
            block1_plane1_visual_drop_extra_z=0.0,
            block2_plane2_visual_drop_extra_z=0.0,
            drop_wait_vx=0.35,
            centerline_approach=True,
        ), profile
    raise ValueError(f"Unknown sequence profile: {profile}")


def yaw_quat(yaw_rad):
    return np.array([np.cos(yaw_rad / 2.0), 0.0, 0.0, np.sin(yaw_rad / 2.0)])


def get_yaw_from_quat(q):
    return np.arctan2(
        2.0 * (q[0] * q[3] + q[1] * q[2]),
        1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2),
    )


def normalize_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def yaw_towards_xy(data, target_xy):
    err = target_xy - data.qpos[:2]
    return np.arctan2(err[1], err[0])


def world_xy_velocity_to_body(yaw, world_vx, world_vy):
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.array(
        [
            c * world_vx + s * world_vy,
            -s * world_vx + c * world_vy,
        ],
        dtype=np.float32,
    )


def centerline_approach_command(cfg, approach_xy, target_yaw):
    def command(data):
        x_err = approach_xy[0] - data.qpos[0]
        y_err = approach_xy[1] - data.qpos[1]
        yaw = get_yaw_from_quat(data.qpos[3:7])
        yaw_err = normalize_angle(target_yaw - yaw)

        world_vx = float(
            np.clip(
                x_err * cfg.centerline_lateral_kp,
                -cfg.centerline_lateral_limit,
                cfg.centerline_lateral_limit,
            )
        )
        world_vy = float(np.clip(y_err * 1.2, 0.25, cfg.approach_speed))
        body_xy = world_xy_velocity_to_body(yaw, world_vx, world_vy)
        wz = float(np.clip(yaw_err * cfg.centerline_yaw_kp, -cfg.centerline_wz_limit, cfg.centerline_wz_limit))
        return np.array([body_xy[0], body_xy[1], wz], dtype=np.float32)

    return command


def xy_target_command(target_xy, speed, min_speed=0.18, kp=1.2):
    target_xy = np.array(target_xy, dtype=float)

    def command(data):
        err = target_xy - data.qpos[:2]
        dist = float(np.linalg.norm(err))
        if dist < 1e-6:
            world_vx = 0.0
            world_vy = 0.0
        else:
            cmd_speed = float(np.clip(dist * kp, min_speed, speed))
            world_vx = err[0] / dist * cmd_speed
            world_vy = err[1] / dist * cmd_speed
        yaw = get_yaw_from_quat(data.qpos[3:7])
        body_xy = world_xy_velocity_to_body(yaw, world_vx, world_vy)
        return np.array([body_xy[0], body_xy[1], 0.0], dtype=np.float32)

    return command


def xy_yaw_target_command(
    target_xy,
    speed,
    target_yaw,
    yaw_kp,
    wz_limit,
    min_speed=0.18,
    kp=1.2,
):
    xy_command = xy_target_command(target_xy, speed, min_speed=min_speed, kp=kp)

    def command(data):
        cmd = xy_command(data).copy()
        yaw = get_yaw_from_quat(data.qpos[3:7])
        yaw_err = normalize_angle(target_yaw - yaw)
        cmd[2] = float(np.clip(yaw_err * yaw_kp, -wz_limit, wz_limit))
        return cmd

    return command


def y_centerline_yaw_command(
    target_x,
    speed,
    target_yaw,
    lateral_kp,
    lateral_limit,
    yaw_kp,
    wz_limit,
):
    def command(data):
        x_err = target_x - data.qpos[0]
        yaw = get_yaw_from_quat(data.qpos[3:7])
        yaw_err = normalize_angle(target_yaw - yaw)
        world_vx = float(np.clip(x_err * lateral_kp, -lateral_limit, lateral_limit))
        world_vy = speed
        body_xy = world_xy_velocity_to_body(yaw, world_vx, world_vy)
        wz = float(np.clip(yaw_err * yaw_kp, -wz_limit, wz_limit))
        return np.array([body_xy[0], body_xy[1], wz], dtype=np.float32)

    return command


def block2_pose(xy, center_z=BLOCK2_CENTER_Z):
    return np.array([xy[0], xy[1], center_z], dtype=float)


def block1_pose(xy=BLOCK1_TELEPORT_CENTER, center_z=BLOCK1_CENTER_Z):
    return np.array([xy[0], xy[1], center_z], dtype=float)


def elevated_pose(pos, extra_z):
    elevated = np.array(pos, dtype=float).copy()
    elevated[2] += extra_z
    return elevated


def block2_approach_xy(approach_gap):
    return np.array(
        [
            BLOCK2_TELEPORT_CENTER[0],
            BLOCK2_TELEPORT_CENTER[1] - BLOCK2_HALF_SIZE - approach_gap,
        ],
        dtype=float,
    )


def viewer_is_running(viewer):
    return viewer is None or viewer.is_running()


def sync_viewer(viewer):
    if viewer is not None:
        viewer.sync()


def set_arena_sliding_friction(model, friction_coef=3.0):
    """Set sliding friction on the floor, fixed platforms, and movable blocks."""
    if friction_coef < 0.0:
        raise ValueError("Friction must be non-negative.")
    changed = 0
    for i in range(model.ngeom):
        body_name = model.body(model.geom_bodyid[i]).name or ""
        if (
            model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE
            or body_name.startswith(("plane", "block"))
        ):
            model.geom_friction[i, 0] = friction_coef
            changed += 1
    return changed


def set_global_sliding_friction(model, friction_coef=3.0):
    """Match H=1 by setting sliding friction on every collision-enabled geom."""
    if friction_coef < 0.0:
        raise ValueError("Friction must be non-negative.")
    collision_mask = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    model.geom_friction[collision_mask, 0] = friction_coef
    return int(np.count_nonzero(collision_mask))


def set_free_body_pose(model, data, body_name, pos, yaw_rad=0.0):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0 or model.body_jntnum[body_id] == 0:
        return False
    joint_id = model.body_jntadr[body_id]
    if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        return False

    qadr = model.jnt_qposadr[joint_id]
    vadr = model.jnt_dofadr[joint_id]
    data.qpos[qadr:qadr + 3] = pos
    data.qpos[qadr + 3:qadr + 7] = yaw_quat(yaw_rad)
    data.qvel[vadr:vadr + 6] = 0.0
    return True


def get_free_body_state(model, data, body_name):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0 or model.body_jntnum[body_id] == 0:
        return None, None
    joint_id = model.body_jntadr[body_id]
    if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        return None, None

    qadr = model.jnt_qposadr[joint_id]
    vadr = model.jnt_dofadr[joint_id]
    return data.qpos[qadr:qadr + 3].copy(), data.qvel[vadr:vadr + 6].copy()


def step_once(controller, model, data, viewer, command):
    tau = controller.step(model, data, command=command)
    data.ctrl[:] = tau
    mujoco.mj_step(model, data)
    sync_viewer(viewer)


def run_until(
    controller,
    model,
    data,
    viewer,
    command,
    timeout_s,
    done_fn,
    label,
):
    steps = int(timeout_s / SIM_DT)
    fixed_command = None if callable(command) else np.array(command, dtype=np.float32)
    cmd_desc = "dynamic" if fixed_command is None else fixed_command.tolist()
    print(f"  {label}: timeout={timeout_s:.2f}s, cmd={cmd_desc}")
    for i in range(steps):
        if not viewer_is_running(viewer):
            break
        if done_fn(data):
            print_status(data, prefix="  reached ")
            return True
        cmd = command(data) if fixed_command is None else fixed_command
        step_once(controller, model, data, viewer, cmd)
        if i % 250 == 0:
            print_status(data, prefix="    ")
    print_status(data, prefix="  timeout ")
    return False


def drive_for_duration(controller, model, data, viewer, command, duration_s, label):
    steps = max(1, int(duration_s / SIM_DT))
    cmd = np.array(command, dtype=np.float32)
    print(f"  {label}: duration={duration_s:.2f}s, cmd={cmd.tolist()}")
    for i in range(steps):
        if not viewer_is_running(viewer):
            break
        step_once(controller, model, data, viewer, cmd)
        if i % 250 == 0:
            print_status(data, prefix="    ")
    print_status(data, prefix="  done ")


def drive_dynamic_for_duration(controller, model, data, viewer, command_fn, duration_s, label):
    steps = max(1, int(duration_s / SIM_DT))
    print(f"  {label}: duration={duration_s:.2f}s, cmd=dynamic")
    for i in range(steps):
        if not viewer_is_running(viewer):
            break
        step_once(controller, model, data, viewer, command_fn(data))
        if i % 250 == 0:
            print_status(data, prefix="    ")
    print_status(data, prefix="  done ")


def wait_for_block_drop(controller, model, data, viewer, cfg):
    steps = max(1, int(cfg.drop_settle_time / SIM_DT))
    cmd = np.array([cfg.drop_wait_vx, 0.0, 0.0], dtype=np.float32)
    print(
        f"  waiting for block2 drop: timeout={cfg.drop_settle_time:.2f}s, "
        f"hold_cmd={cmd.tolist()}"
    )
    for i in range(steps):
        if not viewer_is_running(viewer):
            break

        step_once(controller, model, data, viewer, cmd)
        block_pos, block_vel = get_free_body_state(model, data, "block2")
        if block_pos is None:
            print("  Could not read block2 freejoint state.")
            return False

        speed = float(np.linalg.norm(block_vel[:3]))
        landed = block_pos[2] <= BLOCK2_CENTER_Z + cfg.drop_settle_z_tolerance
        settled = landed and speed <= cfg.drop_settle_speed
        if i % 100 == 0:
            print(
                f"    block_z={block_pos[2]:.3f}, block_speed={speed:.2f}, "
                f"robot_y={data.qpos[1]:.2f}"
            )
        if settled:
            print(
                f"  block2 settled at z={block_pos[2]:.3f}, "
                f"speed={speed:.2f}"
            )
            return True

    block_pos, block_vel = get_free_body_state(model, data, "block2")
    if block_pos is not None:
        print(
            f"  drop wait timeout at block_z={block_pos[2]:.3f}, "
            f"block_speed={float(np.linalg.norm(block_vel[:3])):.2f}"
        )
    return True


def exit_turn_transition(
    controller,
    model,
    data,
    viewer,
    start_cmd,
    end_cmd,
    duration_s,
    final_target_yaw=None,
):
    steps = max(1, int(duration_s / SIM_DT))
    start_cmd = np.array(start_cmd, dtype=np.float32)
    end_cmd = np.array(end_cmd, dtype=np.float32)
    target_text = ""
    if final_target_yaw is not None:
        target_text = f", expected final yaw around {np.degrees(final_target_yaw):.1f} deg"
    print(
        f"  turn-exit transition: {duration_s:.2f}s, "
        f"cmd {start_cmd.tolist()} -> {end_cmd.tolist()}{target_text}"
    )
    for i in range(steps):
        if not viewer_is_running(viewer):
            break
        alpha = (i + 1) / steps
        cmd = (1.0 - alpha) * start_cmd + alpha * end_cmd
        step_once(controller, model, data, viewer, cmd)
        if i % 250 == 0:
            print_status(data, prefix="    ")
    print_status(data, prefix="  transition done ")


def turn_with_gait(
    controller,
    model,
    data,
    viewer,
    target_yaw,
    turn_vx=0.10,
    turn_speed=1.8,
    timeout_s=5.0,
    tolerance_deg=5.0,
    preferred_turn_direction=None,
    abort_fn=None,
    abort_message="Turn aborted by guard.",
):
    turn_direction = None
    if preferred_turn_direction is not None:
        turn_direction = float(np.sign(preferred_turn_direction))
        if turn_direction == 0.0:
            turn_direction = None

    print(
        f"  Turn with gait: target_yaw={np.degrees(target_yaw):.1f} deg, "
        f"turn_vx={turn_vx:.2f}, turn_speed={turn_speed:.2f}"
    )
    start_time = data.time
    last_print = data.time
    last_cmd = np.array([turn_vx, 0.0, 0.0], dtype=np.float32)
    tolerance = np.radians(tolerance_deg)
    previous_yaw_err = None

    while viewer_is_running(viewer) and data.time - start_time < timeout_s:
        yaw = get_yaw_from_quat(data.qpos[3:7])
        yaw_err = normalize_angle(target_yaw - yaw)
        if abort_fn is not None and abort_fn(data):
            print(f"  {abort_message}")
            print_status(data, prefix="  turn guard ")
            return False, last_cmd
        if abs(yaw_err) <= tolerance:
            print_status(data, prefix="  turn done ")
            return True, last_cmd
        if (
            turn_direction is not None
            and previous_yaw_err is not None
            and previous_yaw_err * turn_direction > 0.0
            and yaw_err * turn_direction < 0.0
        ):
            print_status(data, prefix="  turn crossed target ")
            return True, last_cmd

        if turn_direction is not None:
            wz = turn_direction * turn_speed
        else:
            wz = np.sign(yaw_err) * turn_speed
        cmd = np.array([turn_vx, 0.0, wz], dtype=np.float32)
        last_cmd = cmd
        step_once(controller, model, data, viewer, cmd)

        if data.time - last_print >= 0.20:
            print(
                f"    yaw_err={np.degrees(yaw_err):.1f} deg, "
                f"cmd=({turn_vx:.2f}, 0.00, {wz:.2f})",
                end="\r",
            )
            last_print = data.time
        previous_yaw_err = yaw_err

    print_status(data, prefix="  turn timeout ")
    return False, last_cmd


def exit_align_transition(
    controller,
    model,
    data,
    viewer,
    start_vx,
    end_cmd,
    duration_s,
    final_target_yaw=None,
):
    if duration_s <= 0.0:
        return
    exit_turn_transition(
        controller,
        model,
        data,
        viewer,
        start_cmd=[start_vx, 0.0, 0.0],
        end_cmd=end_cmd,
        duration_s=duration_s,
        final_target_yaw=final_target_yaw,
    )


def is_on_or_past_block2(data):
    x, y, z = data.qpos[:3]
    near_x = abs(x - BLOCK2_TELEPORT_CENTER[0]) <= ON_BLOCK_CORRIDOR_HALF_WIDTH
    reached_front_edge = y >= BLOCK2_FRONT_EDGE_Y + 0.05
    not_way_past = y <= BLOCK2_REAR_EDGE_Y + 0.45
    not_collapsed = z >= ON_BLOCK_MIN_BODY_Z
    return near_x and reached_front_edge and not_way_past and not_collapsed


def is_near_xy(data, target_xy, tolerance, min_body_z=0.25):
    dist = float(np.linalg.norm(target_xy - data.qpos[:2]))
    return dist <= tolerance and data.qpos[2] >= min_body_z


def is_at_block2_approach_zone(
    data,
    approach_xy,
    y_tolerance,
    x_tolerance,
    min_body_z=0.25,
):
    x, y, z = data.qpos[:3]
    near_centerline = abs(x - BLOCK2_TELEPORT_CENTER[0]) <= x_tolerance
    reached_staging_y = y >= approach_xy[1] - y_tolerance
    still_before_block = y <= BLOCK2_FRONT_EDGE_Y - 0.03
    not_collapsed = z >= min_body_z
    return near_centerline and reached_staging_y and still_before_block and not_collapsed


def is_on_plane1(data, goal_offset):
    x, y, z = data.qpos[:3]
    within_x = abs(x - PLANE1_CENTER[0]) <= PLANE1_HALF_SIZE[0]
    past_front_edge = y >= PLANE1_CENTER[1] - PLANE1_HALF_SIZE[1] + goal_offset
    not_collapsed = z >= ON_PLANE1_MIN_BODY_Z
    return within_x and past_front_edge and not_collapsed


def is_on_plane1_from_left(data, goal_offset):
    x, y, z = data.qpos[:3]
    within_y = abs(y - PLANE1_CENTER[1]) <= PLANE1_HALF_SIZE[1]
    past_left_edge = x >= PLANE1_CENTER[0] - PLANE1_HALF_SIZE[0] + goal_offset
    not_collapsed = z >= ON_PLANE1_MIN_BODY_Z
    return within_y and past_left_edge and not_collapsed


def is_at_xy_zone(data, target_xy, x_tolerance, y_tolerance, min_body_z):
    x, y, z = data.qpos[:3]
    within_x = abs(x - target_xy[0]) <= x_tolerance
    within_y = abs(y - target_xy[1]) <= y_tolerance
    high_enough = z >= min_body_z
    return within_x and within_y and high_enough


def is_at_xy_yaw_zone(
    data,
    target_xy,
    target_yaw,
    x_tolerance,
    y_tolerance,
    yaw_tolerance_deg,
    min_body_z,
):
    if not is_at_xy_zone(data, target_xy, x_tolerance, y_tolerance, min_body_z):
        return False
    yaw = get_yaw_from_quat(data.qpos[3:7])
    yaw_err_deg = abs(np.degrees(normalize_angle(target_yaw - yaw)))
    return yaw_err_deg <= yaw_tolerance_deg


def is_at_plane1_return_zone(data, target_xy, x_tolerance, y_tolerance):
    return is_at_xy_zone(
        data,
        target_xy,
        x_tolerance,
        y_tolerance,
        ON_PLANE1_MIN_BODY_Z,
    )


def is_on_or_past_block1(model, data, goal_offset):
    x, y, z = data.qpos[:3]
    block_pos, _ = get_free_body_state(model, data, "block1")
    if block_pos is None:
        block_xy = BLOCK1_TELEPORT_CENTER
        block_top_z = BLOCK1_TOP_Z
    else:
        block_xy = block_pos[:2]
        block_top_z = block_pos[2] + BLOCK1_HALF_HEIGHT

    near_x = abs(x - block_xy[0]) <= ON_BLOCK1_CORRIDOR_HALF_WIDTH
    reached_goal_y = y <= block_xy[1] + BLOCK1_HALF_SIZE - goal_offset
    not_way_past = y >= block_xy[1] - BLOCK1_HALF_SIZE - 0.45
    not_collapsed = z >= block_top_z + ON_BLOCK1_MIN_BODY_CLEARANCE
    return near_x and reached_goal_y and not_way_past and not_collapsed


def is_on_or_past_ground_block1(model, data, goal_offset, min_body_z=None):
    x, y, z = data.qpos[:3]
    block_pos, _ = get_free_body_state(model, data, "block1")
    if block_pos is None:
        block_xy = BLOCK1_GROUND_TELEPORT_CENTER
        block_top_z = BLOCK1_HALF_HEIGHT * 2.0
    else:
        block_xy = block_pos[:2]
        block_top_z = block_pos[2] + BLOCK1_HALF_HEIGHT

    near_x = abs(x - block_xy[0]) <= ON_BLOCK1_CORRIDOR_HALF_WIDTH
    reached_goal_y = y >= block_xy[1] - BLOCK1_HALF_SIZE + goal_offset
    not_way_past = y <= block_xy[1] + BLOCK1_HALF_SIZE + 0.45
    min_z = block_top_z + ON_BLOCK1_MIN_BODY_CLEARANCE if min_body_z is None else min_body_z
    not_collapsed = z >= min_z
    return near_x and reached_goal_y and not_way_past and not_collapsed


def is_on_plane2(data, goal_offset):
    x, y, z = data.qpos[:3]
    within_y = abs(y - PLANE2_CENTER[1]) <= PLANE2_HALF_SIZE[1] + 0.25
    reached_safe_x = x >= PLANE2_CENTER[0] - PLANE2_HALF_SIZE[0] + goal_offset
    not_way_past = x <= PLANE2_CENTER[0] + PLANE2_HALF_SIZE[0] + 0.25
    not_collapsed = z >= ON_PLANE2_MIN_BODY_Z
    return within_y and reached_safe_x and not_way_past and not_collapsed


def is_on_plane3(data, goal_offset):
    x, y, z = data.qpos[:3]
    within_y = abs(y - PLANE3_CENTER[1]) <= PLANE3_HALF_SIZE[1] + 0.25
    reached_safe_x = x >= PLANE3_LEFT_EDGE_X + goal_offset
    not_way_past = x <= PLANE3_CENTER[0] + PLANE3_HALF_SIZE[0] + 0.25
    not_collapsed = z >= ON_PLANE3_MIN_BODY_Z
    return within_y and reached_safe_x and not_way_past and not_collapsed


def is_on_plane4(data, goal_offset):
    x, y, z = data.qpos[:3]
    within_x = abs(x - PLANE4_CENTER[0]) <= PLANE4_HALF_SIZE[0] + 0.25
    reached_safe_y = y >= PLANE4_FRONT_EDGE_Y + goal_offset
    not_way_past = y <= PLANE4_CENTER[1] + PLANE4_HALF_SIZE[1] + 0.25
    not_collapsed = z >= ON_PLANE4_MIN_BODY_Z
    return within_x and reached_safe_y and not_way_past and not_collapsed


def is_on_plane5(data, goal_offset):
    x, y, z = data.qpos[:3]
    within_y = abs(y - PLANE5_CENTER[1]) <= PLANE5_HALF_SIZE[1] + 0.25
    reached_safe_x = x >= PLANE5_LEFT_EDGE_X + goal_offset
    not_way_past = x <= PLANE5_CENTER[0] + PLANE5_HALF_SIZE[0] + 0.25
    not_collapsed = z >= ON_PLANE5_MIN_BODY_Z
    return within_y and reached_safe_x and not_way_past and not_collapsed


def is_descended_from_plane5(data):
    x, y, z = data.qpos[:3]
    within_y = abs(y - PLANE5_CENTER[1]) <= PLANE5_HALF_SIZE[1] + 0.35
    back_left_of_plane5 = x <= PLANE5_LEFT_EDGE_X - 0.08
    not_collapsed = z >= ON_PLANE2_MIN_BODY_Z
    return within_y and back_left_of_plane5 and not_collapsed


def is_at_ground_turn_point(data, cfg):
    x, _, z = data.qpos[:3]
    return x <= cfg.ground_turn_x and z <= cfg.ground_turn_max_body_z


def print_status(data, prefix=""):
    pos = data.qpos[:3]
    yaw = np.degrees(get_yaw_from_quat(data.qpos[3:7]))
    print(
        f"{prefix}t={data.time:.2f}s, pos=({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}), "
        f"yaw={yaw:.1f} deg"
    )


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--friction", type=float, default=3.0)
    parser.add_argument(
        "--friction-scope",
        choices=["arena", "global"],
        default="arena",
        help=(
            "Apply sliding friction to arena surfaces only (the tuned sequence "
            "baseline) or to every collision-enabled geom (matching H=1)."
        ),
    )
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--ang-vel-frame", choices=["raw", "local"], default="raw")
    parser.add_argument(
        "--sequence-profile",
        choices=["auto", "default", "robotlab"],
        default="auto",
        help="Runtime tuning profile for policy-specific gait/approach behavior.",
    )
    parser.add_argument(
        "--policy",
        default="go2_moe_cts_high_slope_thre_164k_0.6715.pt",
        help=(
            "Policy filename under go2_rl_gym/deploy/pre_train/go2, or an "
            "absolute policy path."
        ),
    )
    parser.add_argument("--start-y", type=float, default=-2.8)
    return parser


def main():
    runtime_args = build_parser().parse_args()
    cfg, resolved_profile = select_sequence_config(
        CFG,
        runtime_args.policy,
        runtime_args.sequence_profile,
    )
    arena_xml = os.path.join(GO2_RL_GYM_ROOT, "resources", "robots", "go2", "arena.xml")

    print("Loading RL policy...")
    controller = create_go2_controller(
        repo_path=GO2_RL_GYM_ROOT,
        policy_name=runtime_args.policy,
        task="mujoco",
        ang_vel_frame=runtime_args.ang_vel_frame,
    )
    print(f"Policy: {runtime_args.policy}")
    print(f"Sequence profile: {resolved_profile}")
    print(f"Angular velocity observation frame: {controller.ang_vel_frame}")

    print(f"Loading arena: {arena_xml}")
    model = mujoco.MjModel.from_xml_path(arena_xml)
    data = mujoco.MjData(model)
    if runtime_args.friction_scope == "global":
        friction_geom_count = set_global_sliding_friction(
            model,
            friction_coef=runtime_args.friction,
        )
    else:
        friction_geom_count = set_arena_sliding_friction(
            model,
            friction_coef=runtime_args.friction,
        )
    print(
        f"Sliding friction set to {runtime_args.friction} with "
        f"scope={runtime_args.friction_scope} on "
        f"{friction_geom_count} collision-enabled geoms"
    )

    data.qpos[0:3] = [0.0, runtime_args.start_y, 0.42]
    data.qpos[3:7] = yaw_quat(np.pi / 2.0)
    data.qpos[7:19] = controller.default_angles
    data.qvel[:] = 0.0
    if not set_free_body_pose(model, data, "block2", block2_pose(BLOCK2_SPAWN_CENTER)):
        print("WARNING: could not reset block2 freejoint pose")
    mujoco.mj_forward(model, data)

    print("\nSequence target:")
    print(
        f"  block2 spawn center: "
        f"({BLOCK2_SPAWN_CENTER[0]:.2f}, {BLOCK2_SPAWN_CENTER[1]:.2f}, {BLOCK2_CENTER_Z:.3f})"
    )
    print(
        f"  block2 teleport center: "
        f"({BLOCK2_TELEPORT_CENTER[0]:.2f}, {BLOCK2_TELEPORT_CENTER[1]:.2f}, {BLOCK2_CENTER_Z:.3f})"
    )
    print(f"  block2 footprint: {2.0 * BLOCK2_HALF_SIZE:.2f}m x {2.0 * BLOCK2_HALF_SIZE:.2f}m")
    print(f"  block2 top z: {BLOCK2_TOP_Z:.2f}m")
    approach_xy = block2_approach_xy(cfg.approach_gap)
    print(f"  approach point: ({approach_xy[0]:.2f}, {approach_xy[1]:.2f})")
    print(
        f"  approach gate: x_tol={cfg.approach_x_tolerance:.2f}, "
        f"y_tol={cfg.approach_y_tolerance:.2f}, near_tol={cfg.approach_tolerance:.2f}"
    )
    print(
        f"  ground align turn: vx={cfg.align_turn_vx:.2f}, "
        f"wz={cfg.align_turn_speed:.2f}, tol={cfg.turn_tolerance:.1f} deg"
    )
    print(
        f"  centerline approach: {cfg.centerline_approach}, "
        f"pre-climb yaw cmd: vx={cfg.pre_climb_turn_vx:.2f}, "
        f"wz={cfg.pre_climb_turn_speed:.2f}, timeout={cfg.pre_climb_turn_timeout:.2f}s, "
        f"skip<={cfg.pre_climb_skip_yaw_deg:.1f} deg, "
        f"exit={cfg.pre_climb_exit_transition:.2f}s"
    )
    print(
        f"  teleport visual drop extra z: {cfg.teleport_visual_drop_extra_z:.2f}m "
        f"(initial block2 drop z={cfg.teleport_drop_z + cfg.initial_block2_visual_drop_extra_z:.2f}m)"
    )
    print(f"  final face yaw: {cfg.face_yaw_deg:.1f} deg")
    print(f"  plane1 x range: [{PLANE1_CENTER[0] - PLANE1_HALF_SIZE[0]:.2f}, {PLANE1_CENTER[0] + PLANE1_HALF_SIZE[0]:.2f}]")
    print(f"  plane1 front trigger y >= {PLANE1_CENTER[1] - PLANE1_HALF_SIZE[1] + cfg.plane1_goal_offset:.2f}, z >= {ON_PLANE1_MIN_BODY_Z:.2f}")
    print(f"  plane1 deep walk before turn: {cfg.plane1_deep_walk_time:.2f}s")
    print(f"  plane1 turn cmd: vx={cfg.plane1_turn_vx:.2f}, wz={cfg.plane1_turn_speed:.2f}")
    print(f"  plane1 turn direction: {'clockwise' if cfg.block1_turn_direction < 0.0 else 'counter-clockwise'}")
    if cfg.plane1_return_after_turn:
        print(
            f"  plane1 return lane after turn: target=({BLOCK2_TELEPORT_CENTER[0]:.2f}, "
            f"{PLANE1_FRONT_EDGE_Y + cfg.plane1_return_y_offset:.2f}), "
            f"speed={cfg.plane1_return_speed:.2f}, "
            f"x_tol={cfg.plane1_return_x_tolerance:.2f}, "
            f"y_tol={cfg.plane1_return_y_tolerance:.2f}"
        )
        if cfg.plane1_return_align_yaw:
            print(
                f"  plane1 return yaw align: target={cfg.block1_face_yaw_deg:.1f} deg, "
                f"vx={cfg.plane1_return_align_vx:.2f}, "
                f"wz={cfg.plane1_return_align_speed:.2f}, "
                f"timeout={cfg.plane1_return_align_timeout:.2f}s"
            )
    print(
        f"  block1 teleport center: "
        f"({BLOCK1_TELEPORT_CENTER[0]:.2f}, {BLOCK1_TELEPORT_CENTER[1]:.2f}, {BLOCK1_CENTER_Z:.3f})"
    )
    print(f"  block1 top z: {BLOCK1_TOP_Z:.2f}m")
    print(
        f"  block1 drop teleport z: {cfg.block1_drop_z + cfg.block1_plane1_visual_drop_extra_z:.2f}m "
        f"(base={cfg.block1_drop_z:.2f}m)"
    )
    print(f"  block1 climb trigger offset from front edge: {cfg.block1_goal_offset:.2f}m")
    print(
        f"  block1 intended face yaw: {cfg.block1_face_yaw_deg:.1f} deg, "
        f"turn stop yaw: {cfg.block1_turn_stop_yaw_deg:.1f} deg"
    )
    print(
        f"  after block1 left turn yaw: {cfg.after_block1_turn_yaw_deg:.1f} deg, "
        f"turn cmd vx={cfg.after_block1_turn_vx:.2f}, wz={cfg.after_block1_turn_speed:.2f}, "
        f"tol={cfg.after_block1_turn_tolerance:.1f} deg, "
        f"zero_wz_exit={cfg.after_block1_exit_zero_wz}, "
        f"climb time: {cfg.after_block1_climb_time:.2f}s"
    )
    print(
        f"  plane2 trigger x >= "
        f"{PLANE2_CENTER[0] - PLANE2_HALF_SIZE[0] + cfg.plane2_goal_offset:.2f}"
    )
    print(
        f"  plane2 climb speed: {cfg.after_block1_climb_speed:.2f}, "
        f"post-plane2/block2 approach speed: {cfg.plane2_continue_speed:.2f}"
    )
    print(
        f"  block2 plane2 teleport: "
        f"({BLOCK2_PLANE2_TELEPORT_POS[0]:.2f}, {BLOCK2_PLANE2_TELEPORT_POS[1]:.2f}, "
        f"{BLOCK2_PLANE2_TELEPORT_POS[2] + cfg.block2_plane2_visual_drop_extra_z:.3f}); "
        f"target_z={BLOCK2_PLANE2_TELEPORT_POS[2]:.3f}"
    )
    print(
        f"  plane5 trigger x >= {PLANE5_LEFT_EDGE_X + cfg.plane5_goal_offset:.2f}, "
        f"z >= {ON_PLANE5_MIN_BODY_Z:.2f}"
    )
    print(
        f"  plane5 approach target: "
        f"({PLANE5_LEFT_EDGE_X + cfg.plane5_goal_offset + cfg.plane5_entry_target_extra_x:.2f}, "
        f"{cfg.plane5_entry_y:.2f}), speed={cfg.plane2_continue_speed:.2f}, "
        f"post_reach={cfg.plane5_post_reach_time:.2f}s"
    )
    print(
        f"  block3 ground teleport: "
        f"({BLOCK3_GROUND_TELEPORT_POS[0]:.2f}, {BLOCK3_GROUND_TELEPORT_POS[1]:.2f}, "
        f"{BLOCK3_GROUND_TELEPORT_POS[2] + cfg.teleport_visual_drop_extra_z:.3f}); "
        f"target_z={BLOCK3_GROUND_TELEPORT_POS[2]:.3f}"
    )
    print(
        f"  plane5 turn yaw: {cfg.plane5_turn_yaw_deg:.1f} deg, "
        f"cmd vx={cfg.plane5_turn_vx:.2f}, wz={cfg.plane5_turn_speed:.2f}, "
        f"tol={cfg.plane5_turn_tolerance:.1f} deg"
    )
    print(
        f"  plane5 return target source: "
        f"{'recorded entry' if cfg.plane5_return_use_recorded_entry else 'fixed target'}"
    )
    if not cfg.plane5_return_use_recorded_entry:
        print(
            f"  plane5 fixed return target: "
            f"({cfg.plane5_return_x:.2f}, {cfg.plane5_return_y:.2f}), "
            f"x_tol={cfg.plane5_return_x_tolerance:.2f}, "
            f"y_tol={cfg.plane5_return_y_tolerance:.2f}"
        )
    print(
        f"  plane5 descend: speed={cfg.plane5_descend_speed:.2f}, "
        f"time={cfg.plane5_descend_timeout:.2f}s, "
        f"stop_on_goal={cfg.plane5_descend_stop_on_goal}, "
        f"use_xy_target={cfg.plane5_descend_use_xy_target}"
    )
    if cfg.plane5_descend_use_xy_target:
        print(
            f"  plane5 descend target: "
            f"({cfg.plane5_descend_target_x:.2f}, {cfg.plane5_descend_target_y:.2f})"
        )
    if cfg.ground_turn_after_descend:
        print(
            f"  ground turn trigger: x<={cfg.ground_turn_x:.2f}, "
            f"z<={cfg.ground_turn_max_body_z:.2f}, "
            f"target_yaw={cfg.ground_turn_yaw_deg:.1f} deg"
        )
        print(
            f"  ground block1 teleport: "
            f"({cfg.ground_block1_center_x:.2f}, {cfg.ground_block1_center_y:.2f}, "
            f"{BLOCK1_HALF_HEIGHT + cfg.teleport_visual_drop_extra_z:.3f}), "
            f"target_z={BLOCK1_HALF_HEIGHT:.3f}, "
            f"forward speed={cfg.ground_forward_speed:.2f}, "
            f"timeout={cfg.ground_forward_time:.2f}s, "
            f"goal_offset={cfg.ground_block1_goal_offset:.2f}, "
            f"min_z={cfg.ground_block1_min_body_z:.2f}"
        )
        print(
            f"  ground block1 right turn: "
            f"target_yaw={cfg.ground_after_block1_turn_yaw_deg:.1f} deg, "
            f"vx={cfg.ground_after_block1_turn_vx:.2f}, "
            f"wz={cfg.ground_after_block1_turn_speed:.2f}, "
            f"tol={cfg.ground_after_block1_turn_tolerance:.1f} deg"
        )
        print(
            f"  ground block1 to plane1 climb: "
            f"speed={cfg.ground_after_block1_climb_speed:.2f}, "
            f"timeout={cfg.ground_after_block1_climb_time:.2f}s, "
            f"target_x={PLANE1_CENTER[0] - PLANE1_HALF_SIZE[0] + cfg.ground_after_block1_plane1_goal_offset + cfg.ground_after_block1_plane1_extra_offset:.2f}, "
            f"target_offset={cfg.ground_after_block1_plane1_goal_offset + cfg.ground_after_block1_plane1_extra_offset:.2f} "
            f"(extra={cfg.ground_after_block1_plane1_extra_offset:.2f})"
        )
        if cfg.ground_turn_teleport_block3:
            print(
                f"  block3 plane1 teleport during ground block1 turn: "
                f"({BLOCK3_PLANE1_TELEPORT_POS[0]:.2f}, {BLOCK3_PLANE1_TELEPORT_POS[1]:.2f}, "
                f"{BLOCK3_PLANE1_TELEPORT_POS[2] + cfg.teleport_visual_drop_extra_z:.3f}); "
                f"target_z={BLOCK3_PLANE1_TELEPORT_POS[2]:.3f}"
            )
        print(
            f"  plane3 lane: "
            f"({cfg.plane1_to_plane3_lane_x:.2f}, {cfg.plane1_to_plane3_lane_y:.2f}), "
            f"speed={cfg.plane1_to_plane3_lane_speed:.2f}, "
            f"yaw_target={cfg.plane1_to_plane3_lane_yaw_deg:.1f} deg, "
            f"yaw_kp={cfg.plane1_to_plane3_lane_yaw_kp:.2f}, "
            f"wz_limit={cfg.plane1_to_plane3_lane_wz_limit:.2f}, "
            f"yaw_tol={cfg.plane1_to_plane3_lane_yaw_tolerance:.1f} deg, "
            f"x_tol={cfg.plane1_to_plane3_lane_x_tolerance:.2f}, "
            f"y_tol={cfg.plane1_to_plane3_lane_y_tolerance:.2f}"
        )
        print(
            f"  plane3 climb: speed={cfg.plane3_climb_speed:.2f}, "
            f"timeout={cfg.plane3_climb_timeout:.2f}s, "
            f"trigger x>={PLANE3_LEFT_EDGE_X + cfg.plane3_goal_offset:.2f}"
        )
        print(
            f"  plane3 left turn: target_yaw={cfg.plane3_turn_yaw_deg:.1f} deg, "
            f"vx={cfg.plane3_turn_vx:.2f}, wz={cfg.plane3_turn_speed:.2f}, "
            f"tol={cfg.plane3_turn_tolerance:.1f} deg"
        )
        print(
            f"  plane4 climb: speed={cfg.plane4_climb_speed:.2f}, "
            f"timeout={cfg.plane4_climb_timeout:.2f}s, "
            f"trigger y>={PLANE4_FRONT_EDGE_Y + cfg.plane4_goal_offset:.2f}, "
            f"z>={ON_PLANE4_MIN_BODY_Z:.2f}, "
            f"center_x={cfg.plane4_centerline_x:.2f}, "
            f"yaw_target={cfg.plane4_yaw_deg:.1f} deg, "
            f"final_drive={cfg.plane4_final_drive_time:.2f}s @ {cfg.plane4_final_drive_speed:.2f}"
        )
    print_status(data, prefix="  start ")

    if runtime_args.no_viewer:
        run_sequence(controller, model, data, None, cfg)
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = 1
            viewer.cam.distance = 5.0
            time_module.sleep(0.5)
            run_sequence(controller, model, data, viewer, cfg)
            print("\nViewer left open with physics paused at the final state.")
            while viewer.is_running():
                viewer.sync()
                time_module.sleep(0.02)


def run_sequence(controller, model, data, viewer, cfg):
    print("\n" + "=" * 60)
    print("PHASE 0: drop-teleport block2 into the planned path")
    print("=" * 60)
    block2_initial_drop_z = cfg.teleport_drop_z + cfg.initial_block2_visual_drop_extra_z
    if not set_free_body_pose(
        model,
        data,
        "block2",
        block2_pose(BLOCK2_TELEPORT_CENTER, center_z=block2_initial_drop_z),
    ):
        print("  Could not teleport block2; stopping.")
        return
    mujoco.mj_forward(model, data)
    sync_viewer(viewer)
    print(
        f"  block2 teleported above target at "
        f"({BLOCK2_TELEPORT_CENTER[0]:.2f}, {BLOCK2_TELEPORT_CENTER[1]:.2f}, "
        f"{block2_initial_drop_z:.3f}); target_z={BLOCK2_CENTER_Z:.3f}"
    )
    print_status(data, prefix="  robot still at ")
    if not wait_for_block_drop(controller, model, data, viewer, cfg):
        return

    print("\n" + "=" * 60)
    print("PHASE 1: face and walk straight to the front of block2")
    print("=" * 60)
    approach_xy = block2_approach_xy(cfg.approach_gap)
    face_yaw = normalize_angle(np.radians(cfg.face_yaw_deg))
    if cfg.centerline_approach:
        print(
            f"  centerline approach target=({approach_xy[0]:.2f}, {approach_xy[1]:.2f}), "
            f"hold_yaw={cfg.face_yaw_deg:.1f} deg"
        )
        approach_command = centerline_approach_command(cfg, approach_xy, face_yaw)
        approach_label = (
            f"centerline approach to ({approach_xy[0]:.2f}, {approach_xy[1]:.2f})"
        )
    else:
        approach_yaw = normalize_angle(yaw_towards_xy(data, approach_xy))
        print(
            f"  approach target=({approach_xy[0]:.2f}, {approach_xy[1]:.2f}), "
            f"walk_yaw={np.degrees(approach_yaw):.1f} deg"
        )
        aligned_to_approach, _ = turn_with_gait(
            controller,
            model,
            data,
            viewer,
            target_yaw=approach_yaw,
            turn_vx=cfg.align_turn_vx,
            turn_speed=cfg.align_turn_speed,
            tolerance_deg=cfg.turn_tolerance,
            timeout_s=cfg.turn_timeout,
        )
        if not aligned_to_approach:
            print("  Did not face approach point; stopping before straight approach.")
            return

        exit_align_transition(
            controller,
            model,
            data,
            viewer,
            start_vx=cfg.align_turn_vx,
            end_cmd=[cfg.approach_speed, 0.0, 0.0],
            duration_s=cfg.align_exit_transition,
            final_target_yaw=approach_yaw,
        )
        approach_command = [cfg.approach_speed, 0.0, 0.0]
        approach_label = f"straight approach to ({approach_xy[0]:.2f}, {approach_xy[1]:.2f})"

    at_approach = run_until(
        controller,
        model,
        data,
        viewer,
        command=approach_command,
        timeout_s=cfg.approach_timeout,
        done_fn=lambda d: (
            is_at_block2_approach_zone(
                d,
                approach_xy,
                cfg.approach_y_tolerance,
                cfg.approach_x_tolerance,
            )
            or is_near_xy(d, approach_xy, cfg.approach_tolerance)
        ),
        label=approach_label,
    )
    if not at_approach:
        print("  Did not reach block2 approach point; stopping before alignment.")
        return

    print("\n" + "=" * 60)
    print("PHASE 2: face yaw 90 deg before climb")
    print("=" * 60)
    yaw_err = normalize_angle(face_yaw - get_yaw_from_quat(data.qpos[3:7]))
    skip_yaw = np.radians(cfg.pre_climb_skip_yaw_deg)
    last_turn_cmd = np.array([cfg.pre_climb_turn_vx, 0.0, 0.0], dtype=np.float32)
    if skip_yaw > 0.0 and abs(yaw_err) <= skip_yaw:
        aligned = True
        last_turn_cmd = np.array([cfg.approach_speed, 0.0, 0.0], dtype=np.float32)
        print(
            f"  skipping pre-climb yaw correction: yaw_err={np.degrees(yaw_err):.1f} deg "
            f"<= {cfg.pre_climb_skip_yaw_deg:.1f} deg"
        )
    else:
        aligned, last_turn_cmd = turn_with_gait(
            controller,
            model,
            data,
            viewer,
            target_yaw=face_yaw,
            turn_vx=cfg.pre_climb_turn_vx,
            turn_speed=cfg.pre_climb_turn_speed,
            tolerance_deg=cfg.turn_tolerance,
            timeout_s=cfg.pre_climb_turn_timeout,
            abort_fn=(
                lambda d: (
                    cfg.centerline_approach
                    and d.qpos[1] >= BLOCK2_FRONT_EDGE_Y - cfg.pre_climb_abort_margin
                    and abs(normalize_angle(face_yaw - get_yaw_from_quat(d.qpos[3:7])))
                    > np.radians(cfg.turn_tolerance)
                )
            ),
            abort_message="Pre-climb yaw alignment reached block2 edge before yaw settled.",
        )
    if not aligned:
        print("  Did not finish pre-climb yaw alignment; stopping before climb.")
        return

    exit_turn_transition(
        controller,
        model,
        data,
        viewer,
        start_cmd=last_turn_cmd,
        end_cmd=[cfg.climb_speed, 0.0, 0.0],
        duration_s=cfg.pre_climb_exit_transition,
        final_target_yaw=face_yaw,
    )

    print("\n" + "=" * 60)
    print("PHASE 3: climb straight onto teleported block2")
    print("=" * 60)
    on_block = run_until(
        controller,
        model,
        data,
        viewer,
        command=[cfg.climb_speed, 0.0, 0.0],
        timeout_s=cfg.climb_timeout,
        done_fn=is_on_or_past_block2,
        label="straight climb",
    )
    if not on_block:
        print("  Did not reach teleported block2; stopping before plane1.")
        return

    print("\n" + "=" * 60)
    print("PHASE 4: keep walking straight onto plane1")
    print("=" * 60)
    on_plane1 = run_until(
        controller,
        model,
        data,
        viewer,
        command=[cfg.plane1_speed, cfg.plane1_vy, 0.0],
        timeout_s=cfg.plane1_timeout,
        done_fn=lambda d: is_on_plane1(d, cfg.plane1_goal_offset),
        label="straight walk to plane1",
    )
    if not on_plane1:
        print("  Did not reach plane1 before timeout.")
        return

    print("\n" + "=" * 60)
    print("PHASE 5: walk deeper, drop block1, then gait-turn toward -Y")
    print("=" * 60)
    block1_yaw = normalize_angle(np.radians(cfg.block1_face_yaw_deg))
    block1_turn_stop_yaw = normalize_angle(np.radians(cfg.block1_turn_stop_yaw_deg))

    drive_for_duration(
        controller,
        model,
        data,
        viewer,
        command=[cfg.plane1_speed, cfg.plane1_vy, 0.0],
        duration_s=cfg.plane1_deep_walk_time,
        label="walk deeper on plane1 before dropping block1",
    )

    block1_plane1_drop_z = cfg.block1_drop_z + cfg.block1_plane1_visual_drop_extra_z
    if not set_free_body_pose(
        model,
        data,
        "block1",
        block1_pose(center_z=block1_plane1_drop_z),
    ):
        print("  Could not drop-teleport block1; stopping.")
        return
    mujoco.mj_forward(model, data)
    sync_viewer(viewer)
    print(
        f"  block1 drop-teleported above target at "
        f"({BLOCK1_TELEPORT_CENTER[0]:.2f}, {BLOCK1_TELEPORT_CENTER[1]:.2f}, "
        f"{block1_plane1_drop_z:.3f}); drop_base_z={cfg.block1_drop_z:.3f}"
    )
    print_status(data, prefix="  robot before turn ")

    turn_direction = cfg.block1_turn_direction
    print(
        f"  choosing {'clockwise' if turn_direction < 0.0 else 'counter-clockwise'} "
        "turn for the final 180 deg gait turn"
    )
    turned_to_block1, last_turn_cmd = turn_with_gait(
        controller,
        model,
        data,
        viewer,
        target_yaw=block1_turn_stop_yaw,
        turn_vx=cfg.plane1_turn_vx,
        turn_speed=cfg.plane1_turn_speed,
        tolerance_deg=cfg.turn_tolerance,
        timeout_s=cfg.turn_timeout,
        preferred_turn_direction=turn_direction,
    )
    if not turned_to_block1:
        print("  Did not finish yaw -90 turn; stopping before block1.")
        return

    block1_pos, block1_vel = get_free_body_state(model, data, "block1")
    if block1_pos is not None:
        print(
            f"  block1 after turn: pos=({block1_pos[0]:.2f}, {block1_pos[1]:.2f}, {block1_pos[2]:.3f}), "
            f"speed={float(np.linalg.norm(block1_vel[:3])):.2f}"
        )
    print_status(data, prefix="  robot at ")

    if cfg.plane1_return_after_turn:
        plane1_return_xy = np.array(
            [
                BLOCK2_TELEPORT_CENTER[0],
                PLANE1_FRONT_EDGE_Y + cfg.plane1_return_y_offset,
            ],
            dtype=float,
        )
        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=last_turn_cmd,
            end_cmd=[cfg.plane1_return_speed, 0.0, 0.0],
            duration_s=cfg.align_exit_transition,
            final_target_yaw=block1_yaw,
        )

        print("\n" + "=" * 60)
        print("PHASE 5B: diagonal return to the block2-to-plane1 lane")
        print("=" * 60)
        returned_to_lane = run_until(
            controller,
            model,
            data,
            viewer,
            command=xy_target_command(plane1_return_xy, cfg.plane1_return_speed),
            timeout_s=cfg.plane1_return_timeout,
            done_fn=lambda d: is_at_plane1_return_zone(
                d,
                plane1_return_xy,
                cfg.plane1_return_x_tolerance,
                cfg.plane1_return_y_tolerance,
            ),
            label=(
                f"diagonal return to ({plane1_return_xy[0]:.2f}, "
                f"{plane1_return_xy[1]:.2f}) before block1"
            ),
        )
        if not returned_to_lane:
            print("  Did not return to the plane1 lane before block1 approach.")
            return
        last_turn_cmd = np.array([cfg.plane1_return_speed, 0.0, 0.0], dtype=np.float32)
        if cfg.plane1_return_align_yaw:
            print("\n" + "=" * 60)
            print("PHASE 5C: align yaw -90 deg on the returned lane")
            print("=" * 60)
            current_yaw = get_yaw_from_quat(data.qpos[3:7])
            align_yaw_err = normalize_angle(block1_yaw - current_yaw)
            align_turn_direction = float(np.sign(align_yaw_err))
            print(
                f"  shortest yaw correction: err={np.degrees(align_yaw_err):.1f} deg, "
                f"direction={'counter-clockwise' if align_turn_direction > 0.0 else 'clockwise'}"
            )
            aligned_to_block1, last_turn_cmd = turn_with_gait(
                controller,
                model,
                data,
                viewer,
                target_yaw=block1_yaw,
                turn_vx=cfg.plane1_return_align_vx,
                turn_speed=cfg.plane1_return_align_speed,
                tolerance_deg=cfg.turn_tolerance,
                timeout_s=cfg.plane1_return_align_timeout,
                preferred_turn_direction=align_turn_direction,
            )
            if not aligned_to_block1:
                print("  Did not align yaw -90 on the returned lane before block1 approach.")
                return

        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=last_turn_cmd,
            end_cmd=[cfg.block1_speed, 0.0, 0.0],
            duration_s=cfg.align_exit_transition,
            final_target_yaw=block1_yaw,
        )
    else:
        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=last_turn_cmd,
            end_cmd=[cfg.block1_speed, 0.0, 0.0],
            duration_s=cfg.align_exit_transition,
            final_target_yaw=block1_yaw,
        )

    print("\n" + "=" * 60)
    print("PHASE 6: keep walking straight onto teleported block1")
    print("=" * 60)
    on_block1 = run_until(
        controller,
        model,
        data,
        viewer,
        command=[cfg.block1_speed, 0.0, 0.0],
        timeout_s=cfg.block1_timeout,
        done_fn=lambda d: is_on_or_past_block1(model, d, cfg.block1_goal_offset),
        label="straight walk to block1",
    )
    if not on_block1:
        print("  Did not reach teleported block1 before timeout.")
        return

    print("\n" + "=" * 60)
    print("PHASE 6B: teleport block2 onto plane2")
    print("=" * 60)
    block2_plane2_drop_pos = elevated_pose(
        BLOCK2_PLANE2_TELEPORT_POS,
        cfg.block2_plane2_visual_drop_extra_z,
    )
    if not set_free_body_pose(model, data, "block2", block2_plane2_drop_pos):
        print("  Could not teleport block2 onto plane2; stopping.")
        return
    mujoco.mj_forward(model, data)
    sync_viewer(viewer)
    print(
        f"  block2 teleported above plane2 target at "
        f"({block2_plane2_drop_pos[0]:.2f}, {block2_plane2_drop_pos[1]:.2f}, "
        f"{block2_plane2_drop_pos[2]:.3f}); target_z={BLOCK2_PLANE2_TELEPORT_POS[2]:.3f}"
    )
    print_status(data, prefix="  robot on block1 ")

    print("\n" + "=" * 60)
    print("PHASE 7: left turn 90 deg on block1")
    print("=" * 60)
    after_block1_yaw = normalize_angle(np.radians(cfg.after_block1_turn_yaw_deg))
    turned_after_block1, last_turn_cmd = turn_with_gait(
        controller,
        model,
        data,
        viewer,
        target_yaw=after_block1_yaw,
        turn_vx=cfg.after_block1_turn_vx,
        turn_speed=cfg.after_block1_turn_speed,
        tolerance_deg=cfg.after_block1_turn_tolerance,
        timeout_s=cfg.turn_timeout,
        preferred_turn_direction=cfg.after_block1_turn_direction,
    )
    if not turned_after_block1:
        print("  Did not finish left turn on block1; stopping before final climb.")
        return

    exit_turn_transition(
        controller,
        model,
        data,
        viewer,
        start_cmd=(
            [cfg.after_block1_turn_vx, 0.0, 0.0]
            if cfg.after_block1_exit_zero_wz
            else last_turn_cmd
        ),
        end_cmd=[cfg.after_block1_climb_speed, 0.0, 0.0],
        duration_s=cfg.align_exit_transition,
        final_target_yaw=after_block1_yaw,
    )

    print("\n" + "=" * 60)
    print("PHASE 8: climb forward onto plane2")
    print("=" * 60)
    on_plane2 = run_until(
        controller,
        model,
        data,
        viewer,
        command=[cfg.after_block1_climb_speed, 0.0, 0.0],
        timeout_s=cfg.after_block1_climb_time,
        done_fn=lambda d: is_on_plane2(d, cfg.plane2_goal_offset),
        label="climb onto plane2",
    )
    if not on_plane2:
        print("  Did not settle onto plane2 before timeout.")
        return

    print("\n" + "=" * 60)
    print("PHASE 9: continue forward until plane5")
    print("=" * 60)
    plane5_approach_xy = np.array(
        [
            PLANE5_LEFT_EDGE_X + cfg.plane5_goal_offset + cfg.plane5_entry_target_extra_x,
            cfg.plane5_entry_y,
        ],
        dtype=float,
    )
    on_plane5 = run_until(
        controller,
        model,
        data,
        viewer,
        command=xy_target_command(plane5_approach_xy, cfg.plane2_continue_speed),
        timeout_s=cfg.plane2_continue_time,
        done_fn=lambda d: is_on_plane5(d, cfg.plane5_goal_offset),
        label=(
            f"diagonal climb to plane5 lane "
            f"({plane5_approach_xy[0]:.2f}, {plane5_approach_xy[1]:.2f})"
        ),
    )
    if not on_plane5:
        print("  Did not reach plane5 before timeout.")
        return
    if cfg.plane5_post_reach_time > 0.0:
        drive_dynamic_for_duration(
            controller,
            model,
            data,
            viewer,
            command_fn=xy_target_command(plane5_approach_xy, cfg.plane2_continue_speed),
            duration_s=cfg.plane5_post_reach_time,
            label="walk a little deeper on plane5",
        )
    plane5_entry_xy = data.qpos[:2].copy()
    plane5_return_xy = plane5_entry_xy.copy()
    if not cfg.plane5_return_use_recorded_entry:
        plane5_return_xy = np.array([cfg.plane5_return_x, cfg.plane5_return_y], dtype=float)
    print(
        f"  recorded plane5 entry lane at "
        f"({plane5_entry_xy[0]:.2f}, {plane5_entry_xy[1]:.2f})"
    )
    print(
        f"  phase11 return target: "
        f"({plane5_return_xy[0]:.2f}, {plane5_return_xy[1]:.2f}) "
        f"({'recorded' if cfg.plane5_return_use_recorded_entry else 'fixed'})"
    )

    print("\n" + "=" * 60)
    print("PHASE 9B: teleport block3 to the ground target")
    print("=" * 60)
    block3_ground_drop_pos = elevated_pose(
        BLOCK3_GROUND_TELEPORT_POS,
        cfg.teleport_visual_drop_extra_z,
    )
    if not set_free_body_pose(model, data, "block3", block3_ground_drop_pos):
        print("  Could not teleport block3; stopping.")
        return
    mujoco.mj_forward(model, data)
    sync_viewer(viewer)
    print(
        f"  block3 teleported above ground target at "
        f"({block3_ground_drop_pos[0]:.2f}, {block3_ground_drop_pos[1]:.2f}, "
        f"{block3_ground_drop_pos[2]:.3f}); target_z={BLOCK3_GROUND_TELEPORT_POS[2]:.3f}"
    )
    print_status(data, prefix="  robot on plane5 ")

    print("\n" + "=" * 60)
    print("PHASE 10: turn 180 deg on plane5")
    print("=" * 60)
    plane5_turn_yaw = normalize_angle(np.radians(cfg.plane5_turn_yaw_deg))
    turned_on_plane5, last_turn_cmd = turn_with_gait(
        controller,
        model,
        data,
        viewer,
        target_yaw=plane5_turn_yaw,
        turn_vx=cfg.plane5_turn_vx,
        turn_speed=cfg.plane5_turn_speed,
        tolerance_deg=cfg.plane5_turn_tolerance,
        timeout_s=cfg.plane5_turn_timeout,
        preferred_turn_direction=cfg.plane5_turn_direction,
    )
    if not turned_on_plane5:
        print("  Did not finish 180 deg turn on plane5.")
        return

    exit_turn_transition(
        controller,
        model,
        data,
        viewer,
        start_cmd=[cfg.plane5_turn_vx, 0.0, 0.0],
        end_cmd=[cfg.plane5_return_speed, 0.0, 0.0],
        duration_s=cfg.align_exit_transition,
        final_target_yaw=plane5_turn_yaw,
    )

    print("\n" + "=" * 60)
    print("PHASE 11: diagonal return to the plane5 entry lane")
    print("=" * 60)
    returned_to_plane5_entry = run_until(
        controller,
        model,
        data,
        viewer,
        command=xy_target_command(plane5_return_xy, cfg.plane5_return_speed),
        timeout_s=cfg.plane5_return_timeout,
        done_fn=lambda d: is_at_xy_zone(
            d,
            plane5_return_xy,
            cfg.plane5_return_x_tolerance,
            cfg.plane5_return_y_tolerance,
            ON_PLANE5_MIN_BODY_Z,
        ),
        label=(
            f"diagonal return to plane5 lane "
            f"({plane5_return_xy[0]:.2f}, {plane5_return_xy[1]:.2f})"
        ),
    )
    if not returned_to_plane5_entry:
        print("  Did not return to the plane5 entry lane before descending.")
        return

    print("\n" + "=" * 60)
    print("PHASE 12: climb down from plane5")
    print("=" * 60)
    if cfg.plane5_descend_stop_on_goal:
        descended = run_until(
            controller,
            model,
            data,
            viewer,
            command=[cfg.plane5_descend_speed, 0.0, 0.0],
            timeout_s=cfg.plane5_descend_timeout,
            done_fn=is_descended_from_plane5,
            label="forward descent from plane5",
        )
        if not descended:
            print("  Did not descend from plane5 before timeout.")
            return
    else:
        if cfg.plane5_descend_use_xy_target:
            plane5_descend_xy = np.array(
                [cfg.plane5_descend_target_x, cfg.plane5_descend_target_y],
                dtype=float,
            )
            descend_command = xy_target_command(plane5_descend_xy, cfg.plane5_descend_speed)
            if cfg.ground_turn_after_descend:
                reached_ground_turn = run_until(
                    controller,
                    model,
                    data,
                    viewer,
                    command=descend_command,
                    timeout_s=cfg.plane5_descend_timeout,
                    done_fn=lambda d: is_at_ground_turn_point(d, cfg),
                    label=(
                        f"descend toward ground turn point "
                        f"x<={cfg.ground_turn_x:.2f}"
                    ),
                )
                if not reached_ground_turn:
                    print("  Did not reach the ground turn point before timeout.")
                    return
            else:
                drive_dynamic_for_duration(
                    controller,
                    model,
                    data,
                    viewer,
                    command_fn=descend_command,
                    duration_s=cfg.plane5_descend_timeout,
                    label=(
                        f"continue descending toward "
                        f"({plane5_descend_xy[0]:.2f}, {plane5_descend_xy[1]:.2f})"
                    ),
                )
        else:
            drive_for_duration(
                controller,
                model,
                data,
                viewer,
                command=[cfg.plane5_descend_speed, 0.0, 0.0],
                duration_s=cfg.plane5_descend_timeout,
                label="continue descending from plane5",
            )

    if cfg.ground_turn_after_descend:
        print("\n" + "=" * 60)
        print("PHASE 13: right turn 90 deg on the ground")
        print("=" * 60)
        ground_turn_yaw = normalize_angle(np.radians(cfg.ground_turn_yaw_deg))
        turned_on_ground, last_turn_cmd = turn_with_gait(
            controller,
            model,
            data,
            viewer,
            target_yaw=ground_turn_yaw,
            turn_vx=cfg.ground_turn_vx,
            turn_speed=cfg.ground_turn_speed,
            tolerance_deg=cfg.ground_turn_tolerance,
            timeout_s=cfg.ground_turn_timeout,
            preferred_turn_direction=cfg.ground_turn_direction,
        )
        if not turned_on_ground:
            print("  Did not finish the ground yaw 90 turn.")
            return

        print("\n" + "=" * 60)
        print("PHASE 14: teleport block1 to the ground path")
        print("=" * 60)
        ground_block1_xy = np.array(
            [cfg.ground_block1_center_x, cfg.ground_block1_center_y],
            dtype=float,
        )
        ground_block1_drop_pos = block1_pose(
            ground_block1_xy,
            center_z=BLOCK1_HALF_HEIGHT + cfg.teleport_visual_drop_extra_z,
        )
        if not set_free_body_pose(
            model,
            data,
            "block1",
            ground_block1_drop_pos,
        ):
            print("  Could not teleport block1 to the ground path.")
            return
        mujoco.mj_forward(model, data)
        sync_viewer(viewer)
        print(
            f"  block1 teleported above ground path at "
            f"({ground_block1_drop_pos[0]:.2f}, {ground_block1_drop_pos[1]:.2f}, "
            f"{ground_block1_drop_pos[2]:.3f}); target_z={BLOCK1_HALF_HEIGHT:.3f}"
        )
        print_status(data, prefix="  robot before ground forward ")

        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=[cfg.ground_turn_vx, 0.0, 0.0],
            end_cmd=[cfg.ground_forward_speed, 0.0, 0.0],
            duration_s=cfg.align_exit_transition,
            final_target_yaw=ground_turn_yaw,
        )

        print("\n" + "=" * 60)
        print("PHASE 15: walk forward toward ground block1")
        print("=" * 60)
        on_ground_block1 = run_until(
            controller,
            model,
            data,
            viewer,
            command=[cfg.ground_forward_speed, 0.0, 0.0],
            timeout_s=cfg.ground_forward_time,
            done_fn=lambda d: is_on_or_past_ground_block1(
                model,
                d,
                cfg.ground_block1_goal_offset,
                cfg.ground_block1_min_body_z,
            ),
            label="walk forward onto ground block1",
        )
        if not on_ground_block1:
            print("  Did not climb onto ground block1 before timeout.")
            return

        if cfg.ground_turn_teleport_block3:
            print("\n" + "=" * 60)
            print("PHASE 15B: teleport block3 onto plane1")
            print("=" * 60)
            block3_plane1_drop_pos = elevated_pose(
                BLOCK3_PLANE1_TELEPORT_POS,
                cfg.teleport_visual_drop_extra_z,
            )
            if not set_free_body_pose(model, data, "block3", block3_plane1_drop_pos):
                print("  Could not teleport block3 onto plane1.")
                return
            mujoco.mj_forward(model, data)
            sync_viewer(viewer)
            print(
                f"  block3 teleported above plane1 target at "
                f"({block3_plane1_drop_pos[0]:.2f}, {block3_plane1_drop_pos[1]:.2f}, "
                f"{block3_plane1_drop_pos[2]:.3f}); target_z={BLOCK3_PLANE1_TELEPORT_POS[2]:.3f}"
            )

        print("\n" + "=" * 60)
        print("PHASE 16: right turn 90 deg on ground block1")
        print("=" * 60)
        ground_after_block1_yaw = normalize_angle(
            np.radians(cfg.ground_after_block1_turn_yaw_deg)
        )
        turned_after_ground_block1, last_turn_cmd = turn_with_gait(
            controller,
            model,
            data,
            viewer,
            target_yaw=ground_after_block1_yaw,
            turn_vx=cfg.ground_after_block1_turn_vx,
            turn_speed=cfg.ground_after_block1_turn_speed,
            tolerance_deg=cfg.ground_after_block1_turn_tolerance,
            timeout_s=cfg.ground_after_block1_turn_timeout,
            preferred_turn_direction=cfg.ground_after_block1_turn_direction,
        )
        if not turned_after_ground_block1:
            print("  Did not finish the right turn on ground block1.")
            return

        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=[cfg.ground_after_block1_turn_vx, 0.0, 0.0],
            end_cmd=[cfg.ground_after_block1_climb_speed, 0.0, 0.0],
            duration_s=cfg.align_exit_transition,
            final_target_yaw=ground_after_block1_yaw,
        )

        print("\n" + "=" * 60)
        print("PHASE 17: climb forward from ground block1 onto plane1")
        print("=" * 60)
        on_plane1_again = run_until(
            controller,
            model,
            data,
            viewer,
            command=[cfg.ground_after_block1_climb_speed, 0.0, 0.0],
            timeout_s=cfg.ground_after_block1_climb_time,
            done_fn=lambda d: is_on_plane1_from_left(
                d,
                cfg.ground_after_block1_plane1_goal_offset
                + cfg.ground_after_block1_plane1_extra_offset,
            ),
            label="climb forward onto plane1",
        )
        if not on_plane1_again:
            print("  Did not climb from ground block1 onto plane1 before timeout.")
            return

        print("\n" + "=" * 60)
        print("PHASE 18: move to the plane1 lane for plane3")
        print("=" * 60)
        plane3_lane_xy = np.array(
            [
                max(float(data.qpos[0]), cfg.plane1_to_plane3_lane_x),
                cfg.plane1_to_plane3_lane_y,
            ],
            dtype=float,
        )
        plane3_lane_yaw = normalize_angle(np.radians(cfg.plane1_to_plane3_lane_yaw_deg))
        reached_plane3_lane = run_until(
            controller,
            model,
            data,
            viewer,
            command=xy_yaw_target_command(
                plane3_lane_xy,
                cfg.plane1_to_plane3_lane_speed,
                plane3_lane_yaw,
                cfg.plane1_to_plane3_lane_yaw_kp,
                cfg.plane1_to_plane3_lane_wz_limit,
                min_speed=0.05,
            ),
            timeout_s=cfg.plane1_to_plane3_lane_timeout,
            done_fn=lambda d: is_at_xy_yaw_zone(
                d,
                plane3_lane_xy,
                plane3_lane_yaw,
                cfg.plane1_to_plane3_lane_x_tolerance,
                cfg.plane1_to_plane3_lane_y_tolerance,
                cfg.plane1_to_plane3_lane_yaw_tolerance,
                ON_PLANE1_MIN_BODY_Z,
            ),
            label=(
                f"move to plane3 lane "
                f"({plane3_lane_xy[0]:.2f}, {plane3_lane_xy[1]:.2f}), "
                f"yaw->{np.degrees(plane3_lane_yaw):.1f} deg"
            ),
        )
        if not reached_plane3_lane:
            print("  Did not reach the plane3 lane on plane1.")
            return

        print("\n" + "=" * 60)
        print("PHASE 19: climb forward onto plane3")
        print("=" * 60)
        on_plane3 = run_until(
            controller,
            model,
            data,
            viewer,
            command=[cfg.plane3_climb_speed, 0.0, 0.0],
            timeout_s=cfg.plane3_climb_timeout,
            done_fn=lambda d: is_on_plane3(d, cfg.plane3_goal_offset),
            label="climb forward onto plane3",
        )
        if not on_plane3:
            print("  Did not climb onto plane3 before timeout.")
            return

        print("\n" + "=" * 60)
        print("PHASE 20: left turn 90 deg on plane3")
        print("=" * 60)
        plane3_turn_yaw = normalize_angle(np.radians(cfg.plane3_turn_yaw_deg))
        turned_on_plane3, _ = turn_with_gait(
            controller,
            model,
            data,
            viewer,
            plane3_turn_yaw,
            turn_vx=cfg.plane3_turn_vx,
            turn_speed=cfg.plane3_turn_speed,
            timeout_s=cfg.plane3_turn_timeout,
            tolerance_deg=cfg.plane3_turn_tolerance,
            preferred_turn_direction=cfg.plane3_turn_direction,
        )
        if not turned_on_plane3:
            print("  Did not finish the plane3 left turn before timeout.")
            return
        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=[cfg.plane3_turn_vx, 0.0, 0.0],
            end_cmd=[cfg.plane4_climb_speed, 0.0, 0.0],
            duration_s=cfg.align_exit_transition,
            final_target_yaw=plane3_turn_yaw,
        )

        print("\n" + "=" * 60)
        print("PHASE 21: climb forward onto plane4")
        print("=" * 60)
        plane4_yaw = normalize_angle(np.radians(cfg.plane4_yaw_deg))
        plane4_command = y_centerline_yaw_command(
            cfg.plane4_centerline_x,
            cfg.plane4_climb_speed,
            plane4_yaw,
            cfg.plane4_lateral_kp,
            cfg.plane4_lateral_limit,
            cfg.plane4_yaw_kp,
            cfg.plane4_wz_limit,
        )
        on_plane4 = run_until(
            controller,
            model,
            data,
            viewer,
            command=plane4_command,
            timeout_s=cfg.plane4_climb_timeout,
            done_fn=lambda d: is_on_plane4(d, cfg.plane4_goal_offset),
            label=(
                f"centerline climb onto plane4 "
                f"(x->{cfg.plane4_centerline_x:.2f}, yaw->{cfg.plane4_yaw_deg:.1f})"
            ),
        )
        if not on_plane4:
            print("  Did not climb onto plane4 before timeout.")
            return

        print("\n" + "=" * 60)
        print("PHASE 21B: settle deeper onto plane4")
        print("=" * 60)
        drive_dynamic_for_duration(
            controller,
            model,
            data,
            viewer,
            y_centerline_yaw_command(
                cfg.plane4_centerline_x,
                cfg.plane4_final_drive_speed,
                plane4_yaw,
                cfg.plane4_lateral_kp,
                cfg.plane4_lateral_limit,
                cfg.plane4_yaw_kp,
                cfg.plane4_wz_limit,
            ),
            cfg.plane4_final_drive_time,
            "walk a little deeper onto plane4",
        )

    print("\n" + "=" * 60)
    print("SEQUENCE COMPLETE")
    print("=" * 60)
    print_status(data, prefix="  final ")


if __name__ == "__main__":
    main()
