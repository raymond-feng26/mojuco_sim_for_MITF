"""
Standalone H=1 physics sanity runner.

This intentionally does not use the full Figure 5 sequence. It isolates one
movable 9cm block, optional continuation to a 18cm fixed platform, and a
straight velocity command so friction, mass, and placement perturbations are
easier to interpret.
"""

import argparse
import copy
import csv
import os
import sys
import time as time_module
from collections import Counter
from dataclasses import asdict, dataclass

import mujoco
import mujoco.viewer
import numpy as np

from h1_contact_diagnostics import (
    ContactDiagnostics,
    effective_max_seam_opening,
    update_from_mujoco,
)

GO2_RL_GYM_ROOT = os.path.join(os.path.dirname(__file__), "go2_rl_gym")
sys.path.insert(0, GO2_RL_GYM_ROOT)
from Go2RLController import create_go2_controller




NOMINAL_BLOCK_XY = np.array([0.0, -0.4], dtype=float)

PLATFORM_CENTER = np.array([0.0, 1.2], dtype=float)
PLATFORM_HALF_SIZE = np.array([1.2, 1.2], dtype=float)
PLATFORM_TOP_Z = 0.18
PLATFORM_FRONT_Y = float(PLATFORM_CENTER[1] - PLATFORM_HALF_SIZE[1])

DEFAULT_ROBOT_Z = 0.42
DEFAULT_START_Y = -2.4
DEFAULT_POLICY = "go2_moe_cts_v3.3_185k_0.6828_robotlab.pt"
LEG_CALF_BODIES = {"FL_calf", "FR_calf", "RL_calf", "RR_calf"}


@dataclass
class TrialMetrics:
    trial_index: int
    seed: int
    outcome: str
    failure_mode: str
    goal: str
    success_block: bool
    success_platform: bool
    success_time: float
    sim_time: float
    wall_time_s: float
    wall_time_timeout: bool
    friction: float
    floor_friction: float
    block_friction: float
    platform_friction: float
    contact_friction_samples: int
    observed_contact_friction_min: float
    observed_contact_friction_max: float
    block_mass: float
    block_enabled: bool
    block_side_m: float
    block_height_m: float
    block_density_kg_m3: float
    require_block_use: bool
    bridge_used: bool
    block_contact_legs: str
    block_contact_leg_count: int
    condition_id: str
    block_x: float
    block_y: float
    block_yaw_deg: float
    placement_dx: float
    nominal_placement_gap: float
    placement_gap: float
    initial_block_platform_contact_dist: float
    start_x: float
    start_y: float
    robot_yaw_deg: float
    approach_yaw_offset_deg: float
    approach_yaw_noise_sample_deg: float
    approach_yaw_sampling: str
    command_speed: float
    max_body_z: float
    min_body_z: float
    max_abs_roll_deg: float
    max_abs_pitch_deg: float
    max_block_xy_disp: float
    final_block_xy_disp: float
    max_block_speed: float
    max_block_tilt_deg: float
    final_block_tilt_deg: float
    block_rocked: bool
    block_toppled: bool
    block_final_tipped: bool
    block_final_shifted: bool
    final_robot_x: float
    final_robot_y: float
    final_robot_z: float
    final_robot_yaw_deg: float
    target_yaw_deg: float
    final_yaw_error_deg: float
    max_abs_yaw_error_deg: float
    yaw_at_block_success_deg: float
    yaw_error_at_block_success_deg: float
    yaw_ok: bool
    edge_ok: bool
    final_attitude_ok: bool
    block_stable: bool
    continuation_success: bool
    full_support_ok: bool
    foot_entered_gap: bool
    gap_contact_legs: str
    usable_success: bool
    final_lateral_offset: float
    final_edge_margin: float
    max_block_support_legs: int
    max_platform_support_legs: int
    platform_top_z: float
    effective_max_seam_opening_m: float
    calf_block_contact_samples: int
    calf_platform_contact_samples: int
    min_calf_block_contact_dist_m: float
    min_calf_platform_contact_dist_m: float
    max_calf_block_penetration_m: float
    max_calf_platform_penetration_m: float
    max_calf_block_normal_force_n: float
    max_calf_platform_normal_force_n: float
    max_abs_qacc: float
    max_abs_qvel: float
    max_abs_ctrl: float


def yaw_quat(yaw_rad):
    return np.array([np.cos(yaw_rad / 2.0), 0.0, 0.0, np.sin(yaw_rad / 2.0)])


def normalize_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def quat_to_rpy(q):
    qw, qx, qy, qz = q
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def geom_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)


def body_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def set_named_geom_friction(model, name, friction):
    if friction < 0.0:
        raise ValueError("Friction must be non-negative.")
    gid = geom_id(model, name)
    if gid < 0:
        raise ValueError(f"Geom not found: {name}")
    model.geom_friction[gid, 0] = friction


def set_global_sliding_friction(model, friction):
    """Set the one-sided sliding coefficient on every collision-enabled geom."""
    if friction < 0.0:
        raise ValueError("Friction must be non-negative.")
    collision_mask = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    model.geom_friction[collision_mask, 0] = friction
    return int(np.count_nonzero(collision_mask))


def set_surface_friction(model, floor_friction, block_friction, platform_friction):
    set_named_geom_friction(model, "floor", floor_friction)
    set_named_geom_friction(model, "test_block_geom", block_friction)
    set_named_geom_friction(model, "goal_platform_geom", platform_friction)


def configure_platform_top_z(model, data, top_z):
    """Set the fixed goal platform's top surface height in metres."""
    if top_z <= 0.0:
        raise ValueError("Platform top height must be positive.")
    geom = geom_id(model, "goal_platform_geom")
    body = body_id(model, "goal_platform")
    half_height = float(top_z) / 2.0
    model.geom_size[geom, 2] = half_height
    model.body_pos[body, 2] = half_height
    if hasattr(mujoco, "mj_setConst"):
        mujoco.mj_setConst(model, data)
    mujoco.mj_forward(model, data)


def block_half_size(args):
    return np.array([args.block_side / 2.0, args.block_side / 2.0], dtype=float)


def block_half_height(args):
    return float(args.block_height) / 2.0


def configure_block_geometry(model, data, side, height, mass):
    """Set the movable box geometry and physically consistent box inertia."""
    if side <= 0.0 or height <= 0.0 or mass <= 0.0:
        raise ValueError("Block side, height, and mass must be positive.")
    geom = geom_id(model, "test_block_geom")
    body = body_id(model, "test_block")
    half_side = float(side) / 2.0
    half_height = float(height) / 2.0
    model.geom_size[geom, :] = [half_side, half_side, half_height]
    model.body_mass[body] = float(mass)
    # Principal moments for a homogeneous box with full dimensions side, side, height.
    model.body_inertia[body, :] = [
        mass * (side * side + height * height) / 12.0,
        mass * (side * side + height * height) / 12.0,
        mass * side * side / 6.0,
    ]
    if hasattr(mujoco, "mj_setConst"):
        mujoco.mj_setConst(model, data)
    mujoco.mj_forward(model, data)


def configure_scene_geometry(model, data, args):
    configure_platform_top_z(model, data, args.platform_top_z)
    configure_block_geometry(model, data, args.block_side, args.block_height, args.block_mass)


def set_body_mass(model, data, name, mass):
    if mass <= 0.0:
        raise ValueError("Mass must be positive.")
    bid = body_id(model, name)
    if bid < 0:
        raise ValueError(f"Body not found: {name}")
    current = float(model.body_mass[bid])
    if current <= 0.0:
        raise ValueError(f"Body has non-positive mass: {name}")
    ratio = mass / current
    model.body_mass[bid] = mass
    model.body_inertia[bid, :] *= ratio
    if hasattr(mujoco, "mj_setConst"):
        mujoco.mj_setConst(model, data)


def set_free_body_pose(model, data, name, pos, yaw_rad=0.0):
    bid = body_id(model, name)
    if bid < 0 or model.body_jntnum[bid] == 0:
        return False
    jid = model.body_jntadr[bid]
    if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
        return False
    qadr = model.jnt_qposadr[jid]
    vadr = model.jnt_dofadr[jid]
    data.qpos[qadr:qadr + 3] = pos
    data.qpos[qadr + 3:qadr + 7] = yaw_quat(yaw_rad)
    data.qvel[vadr:vadr + 6] = 0.0
    return True


def get_free_body_state(model, data, name):
    bid = body_id(model, name)
    if bid < 0 or model.body_jntnum[bid] == 0:
        return None, None, None
    jid = model.body_jntadr[bid]
    if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
        return None, None, None
    qadr = model.jnt_qposadr[jid]
    vadr = model.jnt_dofadr[jid]
    pos = data.qpos[qadr:qadr + 3].copy()
    quat = data.qpos[qadr + 3:qadr + 7].copy()
    vel = data.qvel[vadr:vadr + 6].copy()
    return pos, quat, vel


def viewer_is_running(viewer):
    return viewer is None or viewer.is_running()


def sync_viewer(viewer):
    if viewer is not None:
        viewer.sync()


def step_once(controller, model, data, viewer, command):
    data.ctrl[:] = controller.step(model, data, command=command)
    mujoco.mj_step(model, data)
    sync_viewer(viewer)


def robot_pose(data):
    pos = data.qpos[:3].copy()
    roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
    return pos, roll, pitch, yaw


def surface_local_xy(world_xy, center_xy, yaw):
    delta = np.asarray(world_xy, dtype=float) - np.asarray(center_xy, dtype=float)
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.array([c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]])


def support_edge_margin(world_xy, center_xy, half_size, yaw=0.0):
    local_xy = surface_local_xy(world_xy, center_xy, yaw)
    clearances = np.asarray(half_size, dtype=float) - np.abs(local_xy)
    return float(np.min(clearances))


def rotated_box_half_extent(half_size, yaw):
    c = abs(float(np.cos(yaw)))
    s = abs(float(np.sin(yaw)))
    return np.array(
        [half_size[0] * c + half_size[1] * s, half_size[0] * s + half_size[1] * c],
        dtype=float,
    )


def is_robot_fallen(data, roll_limit_rad, pitch_limit_rad):
    pos, roll, pitch, _ = robot_pose(data)
    return (
        pos[2] < 0.18
        or abs(roll) > roll_limit_rad
        or abs(pitch) > pitch_limit_rad
    )


def is_on_block(data, block_pos, block_quat, args):
    pos, roll, pitch, _ = robot_pose(data)
    _, _, block_yaw = quat_to_rpy(block_quat)
    edge_margin = support_edge_margin(pos[:2], block_pos[:2], block_half_size(args), block_yaw)
    safely_inside = edge_margin >= args.success_edge_margin
    high_enough = pos[2] >= args.on_block_min_z
    upright = (
        abs(roll) <= np.radians(args.success_roll_limit_deg)
        and abs(pitch) <= np.radians(args.success_pitch_limit_deg)
    )
    return safely_inside and high_enough and upright


def is_on_platform(data, args):
    pos, roll, pitch, _ = robot_pose(data)
    edge_margin = support_edge_margin(pos[:2], PLATFORM_CENTER, PLATFORM_HALF_SIZE)
    safely_inside = edge_margin >= args.success_edge_margin
    min_z = (
        args.on_platform_min_z
        if args.on_platform_min_z is not None
        else args.platform_top_z + args.platform_base_clearance
    )
    high_enough = pos[2] >= min_z
    upright = (
        abs(roll) <= np.radians(args.success_roll_limit_deg)
        and abs(pitch) <= np.radians(args.success_pitch_limit_deg)
    )
    return safely_inside and high_enough and upright


def support_leg_contacts(model, data, surface_geom_name, surface_top_z, z_tolerance):
    surface_gid = geom_id(model, surface_geom_name)
    contacts = set()
    for index in range(data.ncon):
        contact = data.contact[index]
        if int(contact.efc_address) < 0:
            continue
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        if geom1 == surface_gid:
            other_gid = geom2
        elif geom2 == surface_gid:
            other_gid = geom1
        else:
            continue
        if float(contact.pos[2]) < surface_top_z - z_tolerance:
            continue
        other_body_id = int(model.geom_bodyid[other_gid])
        other_body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, other_body_id)
        if other_body_name in LEG_CALF_BODIES:
            contacts.add(other_body_name)
    return contacts


def calf_contacts_on_floor_in_gap(model, data, block_pos, block_quat, args, tolerance):
    _, _, block_yaw = quat_to_rpy(block_quat)
    half_extent = rotated_box_half_extent(block_half_size(args), block_yaw)
    block_front_y = float(block_pos[1] + half_extent[1])
    if block_front_y >= PLATFORM_FRONT_Y - tolerance:
        return set()

    floor_gid = geom_id(model, "floor")
    contacts = set()
    for index in range(data.ncon):
        contact = data.contact[index]
        if int(contact.efc_address) < 0:
            continue
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        if geom1 == floor_gid:
            other_gid = geom2
        elif geom2 == floor_gid:
            other_gid = geom1
        else:
            continue
        contact_x = float(contact.pos[0])
        contact_y = float(contact.pos[1])
        inside_gap_y = block_front_y + tolerance < contact_y < PLATFORM_FRONT_Y - tolerance
        near_block_x = abs(contact_x - block_pos[0]) <= half_extent[0] + 0.05
        if not (inside_gap_y and near_block_x):
            continue
        other_body_id = int(model.geom_bodyid[other_gid])
        other_body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, other_body_id)
        if other_body_name in LEG_CALF_BODIES:
            contacts.add(other_body_name)
    return contacts


def geom_pair_min_contact_distance(model, data, first_name, second_name):
    first_gid = geom_id(model, first_name)
    second_gid = geom_id(model, second_name)
    distances = []
    for index in range(data.ncon):
        contact = data.contact[index]
        pair = {int(contact.geom1), int(contact.geom2)}
        if pair == {first_gid, second_gid}:
            distances.append(float(contact.dist))
    return min(distances) if distances else np.nan


def update_contact_friction_stats(data, stats):
    for index in range(data.ncon):
        contact = data.contact[index]
        if int(contact.efc_address) < 0:
            continue
        friction = float(contact.friction[0])
        stats["count"] += 1
        stats["min"] = min(stats["min"], friction)
        stats["max"] = max(stats["max"], friction)


def append_csv(path, metrics):
    if not path:
        return
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    exists = os.path.exists(path)
    row = asdict(metrics)
    fieldnames = list(row.keys())
    if exists:
        with open(path, "r", newline="") as existing_file:
            existing_fields = csv.DictReader(existing_file).fieldnames
        if existing_fields != fieldnames:
            raise ValueError(
                f"CSV schema does not match the current runner: {path}. "
                "Use a new output file."
            )
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def print_status(data, model, prefix="", target_yaw_rad=None, block_xy=None):
    pos, roll, pitch, yaw = robot_pose(data)
    block_pos, block_quat, block_vel = get_free_body_state(model, data, "test_block")
    if block_xy is None and block_pos is not None:
        block_xy = block_pos[:2]
    extra_text = ""
    if target_yaw_rad is not None:
        yaw_err = np.degrees(normalize_angle(yaw - target_yaw_rad))
        extra_text += f", yaw_err={yaw_err:.1f}"
    if block_xy is not None:
        extra_text += f", lateral_x={pos[0] - block_xy[0]:.2f}"
    block_text = ""
    if block_pos is not None:
        block_roll, block_pitch, block_yaw = quat_to_rpy(block_quat)
        block_text = (
            f", block=({block_pos[0]:.2f}, {block_pos[1]:.2f}, {block_pos[2]:.3f}), "
            f"block_rpy=({np.degrees(block_roll):.1f}, "
            f"{np.degrees(block_pitch):.1f}, {np.degrees(block_yaw):.1f})"
        )
    print(
        f"{prefix}t={data.time:.2f}s, robot=({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}), "
        f"rpy=({np.degrees(roll):.1f}, {np.degrees(pitch):.1f}, {np.degrees(yaw):.1f})"
        f"{extra_text}{block_text}"
    )


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", default=os.path.join(GO2_RL_GYM_ROOT, "resources", "robots", "go2", "h1_step_bridge.xml"))
    parser.add_argument("--policy", default=DEFAULT_POLICY)
    parser.add_argument("--ang-vel-frame", choices=["raw", "local"], default="raw")
    parser.add_argument("--no-viewer", action="store_true")

    parser.add_argument("--goal", choices=["block", "platform"], default="block")
    parser.add_argument(
        "--no-block",
        dest="block_enabled",
        action="store_false",
        help="Move the block outside the route for a direct-platform control.",
    )
    parser.set_defaults(block_enabled=True)
    parser.add_argument(
        "--require-block-use",
        action="store_true",
        help="Require two or more leg bodies to contact the block before platform success counts as usable.",
    )
    parser.add_argument("--min-block-contact-legs", type=int, default=2)
    parser.add_argument("--condition-id", default="single_run")
    parser.add_argument("--duration", type=float, default=7.0)
    parser.add_argument(
        "--max-trial-wall-time-s",
        type=float,
        default=None,
        help=(
            "Stop and record a failure when one trial exceeds this wall-clock "
            "budget; disabled by default."
        ),
    )
    parser.add_argument("--speed", type=float, default=0.9)
    parser.add_argument("--hold-time", type=float, default=0.35)
    parser.add_argument("--verbose-every", type=float, default=0.5)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument(
        "--friction",
        type=float,
        default=3.0,
        help="Global sliding friction applied to every collision-enabled geom.",
    )
    parser.add_argument(
        "--friction-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=None,
        help="Uniformly sample global friction per trial; overrides --friction.",
    )
    parser.add_argument("--floor-friction", type=float, default=None)
    parser.add_argument("--block-friction", type=float, default=None)
    parser.add_argument("--platform-friction", type=float, default=None)
    parser.add_argument("--block-mass", type=float, default=5.0)
    parser.add_argument(
        "--block-mass-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=None,
        help="Uniformly sample block mass per trial; overrides --block-mass.",
    )
    parser.add_argument("--block-side", type=float, default=0.8, help="Square block side length in metres.")
    parser.add_argument("--block-height", type=float, default=0.09, help="Block top height in metres.")

    parser.add_argument("--block-x", type=float, default=float(NOMINAL_BLOCK_XY[0]))
    parser.add_argument("--block-y", type=float, default=float(NOMINAL_BLOCK_XY[1]))
    parser.add_argument("--block-yaw-deg", type=float, default=0.0)
    parser.add_argument(
        "--forced-block-yaw-deg",
        type=float,
        default=None,
        help=(
            "Diagnostic override for the final sampled block yaw. The random "
            "draw is still consumed so every other nuisance sample is unchanged."
        ),
    )
    parser.add_argument(
        "--noise-xy",
        type=float,
        default=0.0,
        help=(
            "Constrained placement noise: sample lateral x in [-A,A] and a "
            "nonpenetrating block-platform gap in [0,A]."
        ),
    )
    parser.add_argument("--noise-yaw-deg", type=float, default=0.0)
    parser.add_argument("--initial-penetration-tolerance", type=float, default=1e-4)

    parser.add_argument("--start-x", type=float, default=0.0)
    parser.add_argument("--start-y", type=float, default=DEFAULT_START_Y)
    parser.add_argument("--approach-yaw-offset-deg", type=float, default=0.0)
    parser.add_argument(
        "--approach-yaw-noise-deg",
        type=float,
        default=0.0,
        help="Uniform +/- approach-yaw perturbation sampled independently per trial.",
    )
    parser.add_argument(
        "--balanced-approach-yaw",
        action="store_true",
        help=(
            "Use paired, sign-balanced approach-yaw noise. Requires an even "
            "--num-trials and positive --approach-yaw-noise-deg."
        ),
    )
    parser.add_argument("--target-yaw-deg", type=float, default=90.0)
    parser.add_argument("--success-yaw-limit-deg", type=float, default=20.0)
    parser.add_argument(
        "--require-yaw",
        action="store_true",
        help="Deprecated compatibility flag; usable_success always requires valid yaw.",
    )

    parser.add_argument("--drop-height", type=float, default=0.0)
    parser.add_argument("--settle-time", type=float, default=0.85)
    parser.add_argument("--settle-vx", type=float, default=0.35)
    parser.add_argument("--drop-settle-speed", type=float, default=0.08)

    parser.add_argument("--block-slide-threshold", type=float, default=0.05)
    parser.add_argument("--block-tip-threshold-deg", type=float, default=10.0)
    parser.add_argument(
        "--block-topple-threshold-deg",
        type=float,
        default=45.0,
        help="Diagnostic only: large transient rotation; legacy usable-success still uses the tip threshold.",
    )
    parser.add_argument("--fall-roll-limit-deg", type=float, default=85.0)
    parser.add_argument("--fall-pitch-limit-deg", type=float, default=85.0)
    parser.add_argument("--success-roll-limit-deg", type=float, default=30.0)
    parser.add_argument("--success-pitch-limit-deg", type=float, default=30.0)
    parser.add_argument("--success-edge-margin", type=float, default=0.12)
    parser.add_argument("--support-contact-z-tolerance", type=float, default=0.025)
    parser.add_argument("--gap-contact-boundary-tolerance", type=float, default=0.003)
    parser.add_argument(
        "--allow-partial-support",
        action="store_true",
        help="Allow physical success without all four legs transitioning onto the target.",
    )
    parser.add_argument("--on-block-min-z", type=float, default=0.30)
    parser.add_argument(
        "--platform-top-z",
        type=float,
        default=PLATFORM_TOP_Z,
        help="Fixed platform top-surface height in metres.",
    )
    parser.add_argument(
        "--on-platform-min-z",
        type=float,
        default=None,
        help="Optional absolute base-height success threshold; defaults to platform height + clearance.",
    )
    parser.add_argument(
        "--platform-base-clearance",
        type=float,
        default=0.22,
        help="Required base height above the platform when --on-platform-min-z is omitted.",
    )

    parser.add_argument("--csv", default=None)
    return parser


def sample_range(rng, bounds, fallback, name):
    if bounds is None:
        return float(fallback)
    low, high = map(float, bounds)
    if low > high:
        raise ValueError(f"{name} range must satisfy MIN <= MAX.")
    return float(rng.uniform(low, high))


def balanced_signed_samples(seed, magnitude, count):
    """Return shuffled +/- pairs with matched uniformly sampled magnitudes."""
    rng = np.random.default_rng(seed)
    magnitudes = rng.uniform(0.0, magnitude, size=count // 2)
    samples = np.concatenate((magnitudes, -magnitudes))
    rng.shuffle(samples)
    return samples


def validate_args(args):
    if args.num_trials <= 0:
        raise ValueError("--num-trials must be positive.")
    if args.max_trial_wall_time_s is not None and args.max_trial_wall_time_s <= 0.0:
        raise ValueError("--max-trial-wall-time-s must be positive when supplied.")
    if args.friction < 0.0:
        raise ValueError("--friction must be non-negative.")
    if args.block_mass <= 0.0:
        raise ValueError("--block-mass must be positive.")
    if args.block_side <= 0.0 or args.block_height <= 0.0:
        raise ValueError("--block-side and --block-height must be positive.")
    if args.block_topple_threshold_deg <= args.block_tip_threshold_deg:
        raise ValueError("--block-topple-threshold-deg must be greater than --block-tip-threshold-deg.")
    if args.min_block_contact_legs < 1 or args.min_block_contact_legs > len(LEG_CALF_BODIES):
        raise ValueError("--min-block-contact-legs must be between 1 and 4.")
    if args.platform_top_z <= 0.0:
        raise ValueError("--platform-top-z must be positive.")
    if args.platform_base_clearance < 0.0:
        raise ValueError("--platform-base-clearance must be non-negative.")
    if args.noise_xy < 0.0 or args.noise_yaw_deg < 0.0 or args.approach_yaw_noise_deg < 0.0:
        raise ValueError("Noise magnitudes must be non-negative.")
    if args.success_edge_margin < 0.0:
        raise ValueError("--success-edge-margin must be non-negative.")
    if args.initial_penetration_tolerance < 0.0:
        raise ValueError("--initial-penetration-tolerance must be non-negative.")
    if args.gap_contact_boundary_tolerance < 0.0:
        raise ValueError("--gap-contact-boundary-tolerance must be non-negative.")
    if args.friction_range is not None and min(args.friction_range) < 0.0:
        raise ValueError("--friction-range values must be non-negative.")
    if args.block_mass_range is not None and min(args.block_mass_range) <= 0.0:
        raise ValueError("--block-mass-range values must be positive.")
    if args.balanced_approach_yaw:
        if args.approach_yaw_noise_deg <= 0.0:
            raise ValueError(
                "--balanced-approach-yaw requires positive "
                "--approach-yaw-noise-deg."
            )
        if args.num_trials % 2 != 0:
            raise ValueError(
                "--balanced-approach-yaw requires an even --num-trials."
            )


def run_trial(controller, model, data, viewer, args, trial):
    rng = np.random.default_rng(args.seed)
    sampled_friction = sample_range(rng, args.friction_range, args.friction, "friction")
    sampled_block_mass = sample_range(rng, args.block_mass_range, args.block_mass, "block mass")
    active_block_half_size = block_half_size(args)
    active_block_half_height = block_half_height(args)
    placement_dx = float(rng.uniform(-args.noise_xy, args.noise_xy))
    placement_gap_noise = float(rng.uniform(0.0, args.noise_xy))
    noise_yaw = rng.uniform(-args.noise_yaw_deg, args.noise_yaw_deg)
    forced_approach_yaw_noise = getattr(
        args,
        "forced_approach_yaw_noise_deg",
        None,
    )
    if forced_approach_yaw_noise is None:
        approach_yaw_noise = rng.uniform(
            -args.approach_yaw_noise_deg,
            args.approach_yaw_noise_deg,
        )
    else:
        approach_yaw_noise = float(forced_approach_yaw_noise)
    forced_block_yaw_deg = getattr(args, "forced_block_yaw_deg", None)
    if forced_block_yaw_deg is None:
        block_yaw_deg = args.block_yaw_deg + float(noise_yaw)
    else:
        block_yaw_deg = float(forced_block_yaw_deg)
    block_yaw = np.radians(block_yaw_deg)
    nominal_yaw = np.radians(args.block_yaw_deg)
    nominal_half_extent = rotated_box_half_extent(active_block_half_size, nominal_yaw)
    nominal_placement_gap = max(
        0.0,
        PLATFORM_FRONT_Y - (args.block_y + nominal_half_extent[1]),
    )
    placement_gap = nominal_placement_gap + placement_gap_noise
    sampled_half_extent = rotated_box_half_extent(active_block_half_size, block_yaw)
    block_xy = np.array(
        [
            args.block_x + placement_dx,
            PLATFORM_FRONT_Y - sampled_half_extent[1] - placement_gap,
        ],
        dtype=float,
    )
    if not args.block_enabled:
        # Keep the free block in the model but outside the course.  This makes
        # a direct-platform control explicit and leaves the XML untouched.
        block_xy = np.array([100.0, -100.0], dtype=float)
        placement_dx = 0.0
        nominal_placement_gap = 0.0
        placement_gap = 0.0

    collision_geom_count = set_global_sliding_friction(model, sampled_friction)
    floor_friction = sampled_friction if args.floor_friction is None else args.floor_friction
    block_friction = sampled_friction if args.block_friction is None else args.block_friction
    platform_friction = sampled_friction if args.platform_friction is None else args.platform_friction
    set_surface_friction(model, floor_friction, block_friction, platform_friction)
    set_body_mass(model, data, "test_block", sampled_block_mass)

    sampled_approach_yaw_offset = args.approach_yaw_offset_deg + float(approach_yaw_noise)
    if args.balanced_approach_yaw:
        approach_yaw_sampling = "balanced_paired_uniform"
    elif args.approach_yaw_noise_deg > 0.0:
        approach_yaw_sampling = "independent_uniform"
    else:
        approach_yaw_sampling = "fixed"
    robot_yaw = np.radians(90.0 + sampled_approach_yaw_offset)
    target_yaw = np.radians(args.target_yaw_deg)
    data.qpos[0:3] = [args.start_x, args.start_y, DEFAULT_ROBOT_Z]
    data.qpos[3:7] = yaw_quat(robot_yaw)
    data.qpos[7:19] = controller.default_angles
    data.qvel[:] = 0.0
    controller.reset()

    block_center_z = active_block_half_height + max(args.drop_height, 0.0)
    if not set_free_body_pose(
        model,
        data,
        "test_block",
        [block_xy[0], block_xy[1], block_center_z],
        yaw_rad=block_yaw,
    ):
        raise RuntimeError("Could not set test_block pose.")
    mujoco.mj_forward(model, data)
    initial_contact_dist = geom_pair_min_contact_distance(
        model,
        data,
        "test_block_geom",
        "goal_platform_geom",
    )
    if (
        not np.isnan(initial_contact_dist)
        and initial_contact_dist < -args.initial_penetration_tolerance
    ):
        raise RuntimeError(
            "Invalid initial placement: test_block penetrates goal_platform "
            f"by {-initial_contact_dist:.6f} m."
        )

    print("\nH=1 physics sanity trial")
    print(f"  xml: {args.xml}")
    print(f"  policy: {args.policy}")
    print(f"  goal: {args.goal}")
    print(f"  trial: {trial + 1}/{args.num_trials}, seed={args.seed}")
    print(
        f"  global sliding friction: {sampled_friction:.3f} "
        f"({collision_geom_count} collision-enabled geoms)"
    )
    print(
        f"  one-sided floor/block/platform coefficients: "
        f"{floor_friction:.3f}/{block_friction:.3f}/{platform_friction:.3f}"
    )
    if any(
        value is not None
        for value in (args.floor_friction, args.block_friction, args.platform_friction)
    ):
        print("  note: per-geom overrides are one-sided; use observed contact friction below.")
    print(
        f"  block: side={args.block_side:.3f}m, height={args.block_height:.3f}m, "
        f"mass={sampled_block_mass:.3f}kg"
    )
    print(
        f"  block pose target: x={block_xy[0]:.3f}, y={block_xy[1]:.3f}, "
        f"yaw={block_yaw_deg:.1f} deg"
    )
    print(
        f"  constrained placement: dx={placement_dx:.3f}m, "
        f"nominal_gap={nominal_placement_gap:.3f}m, "
        f"sampled_gap={placement_gap:.3f}m, "
        f"initial_contact_dist={initial_contact_dist:.6f}m"
        if not np.isnan(initial_contact_dist)
        else (
            f"  constrained placement: dx={placement_dx:.3f}m, "
            f"nominal_gap={nominal_placement_gap:.3f}m, "
            f"sampled_gap={placement_gap:.3f}m, no initial block-platform contact"
        )
    )
    print(
        f"  robot start: x={args.start_x:.3f}, y={args.start_y:.3f}, "
        f"yaw={np.degrees(robot_yaw):.1f} deg, speed={args.speed:.2f}"
    )
    print(
        f"  target yaw for continuation: {args.target_yaw_deg:.1f} deg "
        f"(limit={args.success_yaw_limit_deg:.1f} deg, "
        "required for usable_success=True)"
    )

    contact_friction_stats = {"count": 0, "min": np.inf, "max": -np.inf}
    contact_diagnostics = ContactDiagnostics()

    command = np.array([args.speed, 0.0, 0.0], dtype=np.float32)
    if args.drop_height > 0.0:
        settle_cmd = np.array([args.settle_vx, 0.0, 0.0], dtype=np.float32)
        settle_steps = int(args.settle_time / model.opt.timestep)
        print(
            f"  settling dropped block for {args.settle_time:.2f}s "
            f"from z={block_center_z:.3f}, settle_cmd={settle_cmd.tolist()}"
        )
        for i in range(settle_steps):
            if not viewer_is_running(viewer):
                break
            step_once(controller, model, data, viewer, settle_cmd)
            update_contact_friction_stats(data, contact_friction_stats)
            update_from_mujoco(model, data, contact_diagnostics, mujoco)
            block_pos, _, block_vel = get_free_body_state(model, data, "test_block")
            if block_pos is None:
                break
            if (
                block_pos[2] <= active_block_half_height + 0.012
                and float(np.linalg.norm(block_vel[:3])) <= args.drop_settle_speed
            ):
                break
        print_status(data, model, prefix="  after settle ", target_yaw_rad=target_yaw, block_xy=block_xy)

    block_initial_pos, _, _ = get_free_body_state(model, data, "test_block")
    if block_initial_pos is None:
        raise RuntimeError("Could not read test_block state.")
    target_block_xy = block_initial_pos[:2].copy()

    max_body_z = -np.inf
    min_body_z = np.inf
    max_abs_roll = 0.0
    max_abs_pitch = 0.0
    max_abs_yaw_error = 0.0
    max_block_disp = 0.0
    max_block_speed = 0.0
    max_block_tilt = 0.0
    first_block_time = None
    first_platform_time = None
    block_window_legs = set()
    platform_window_legs = set()
    gap_contact_legs = set()
    block_contact_legs_seen = set()
    max_block_support_legs = 0
    max_platform_support_legs = 0
    block_support_legs_at_success = 0
    platform_support_legs_at_success = 0
    success_block = False
    success_platform = False
    success_time = -1.0
    yaw_at_block_success = np.nan
    yaw_error_at_block_success = np.nan
    fell = False
    last_print = data.time
    start_time = data.time
    trial_wall_start = time_module.perf_counter()
    wall_time_timeout = False

    roll_limit = np.radians(args.fall_roll_limit_deg)
    pitch_limit = np.radians(args.fall_pitch_limit_deg)
    max_steps = int(args.duration / model.opt.timestep)

    for _ in range(max_steps):
        if (
            args.max_trial_wall_time_s is not None
            and time_module.perf_counter() - trial_wall_start
            >= args.max_trial_wall_time_s
        ):
            wall_time_timeout = True
            break
        if not viewer_is_running(viewer):
            break

        block_pos, block_quat, block_vel = get_free_body_state(model, data, "test_block")
        if block_pos is None:
            raise RuntimeError("Could not read test_block state.")
        pos, roll, pitch, yaw = robot_pose(data)
        block_roll, block_pitch, _ = quat_to_rpy(block_quat)
        yaw_error = normalize_angle(yaw - target_yaw)
        update_contact_friction_stats(data, contact_friction_stats)
        update_from_mujoco(model, data, contact_diagnostics, mujoco)

        block_top_z = float(block_pos[2] + active_block_half_height)
        current_block_legs = support_leg_contacts(
            model,
            data,
            "test_block_geom",
            block_top_z,
            args.support_contact_z_tolerance,
        )
        current_platform_legs = support_leg_contacts(
            model,
            data,
            "goal_platform_geom",
            args.platform_top_z,
            args.support_contact_z_tolerance,
        )
        current_gap_legs = calf_contacts_on_floor_in_gap(
            model,
            data,
            block_pos,
            block_quat,
            args,
            args.gap_contact_boundary_tolerance,
        )
        gap_contact_legs.update(current_gap_legs)
        if args.block_enabled and first_platform_time is None:
            block_contact_legs_seen.update(current_block_legs)
        max_block_support_legs = max(max_block_support_legs, len(current_block_legs))
        max_platform_support_legs = max(max_platform_support_legs, len(current_platform_legs))

        max_body_z = max(max_body_z, float(pos[2]))
        min_body_z = min(min_body_z, float(pos[2]))
        max_abs_roll = max(max_abs_roll, abs(float(roll)))
        max_abs_pitch = max(max_abs_pitch, abs(float(pitch)))
        max_abs_yaw_error = max(max_abs_yaw_error, abs(float(yaw_error)))
        block_disp = float(np.linalg.norm(block_pos[:2] - target_block_xy))
        max_block_disp = max(max_block_disp, block_disp)
        max_block_speed = max(max_block_speed, float(np.linalg.norm(block_vel[:3])))
        max_block_tilt = max(max_block_tilt, abs(float(block_roll)), abs(float(block_pitch)))

        if is_on_block(data, block_pos, block_quat, args):
            if first_block_time is None:
                first_block_time = data.time
                block_window_legs.clear()
            block_window_legs.update(current_block_legs)
            max_block_support_legs = max(max_block_support_legs, len(block_window_legs))
            full_block_support = len(block_window_legs) == len(LEG_CALF_BODIES)
            if (
                data.time - first_block_time >= args.hold_time
                and (full_block_support or args.allow_partial_support)
            ):
                success_block = True
                block_support_legs_at_success = len(block_window_legs)
                if np.isnan(yaw_at_block_success):
                    yaw_at_block_success = yaw
                    yaw_error_at_block_success = yaw_error
                if args.goal == "block":
                    success_time = data.time - start_time
                    break
        else:
            first_block_time = None
            block_window_legs.clear()

        if is_on_platform(data, args):
            if first_platform_time is None:
                first_platform_time = data.time
                platform_window_legs.clear()
            platform_window_legs.update(current_platform_legs)
            max_platform_support_legs = max(max_platform_support_legs, len(platform_window_legs))
            full_platform_support = len(platform_window_legs) == len(LEG_CALF_BODIES)
            if (
                data.time - first_platform_time >= args.hold_time
                and (full_platform_support or args.allow_partial_support)
            ):
                success_platform = True
                platform_support_legs_at_success = len(platform_window_legs)
                if args.goal == "platform":
                    success_time = data.time - start_time
                    break
        else:
            first_platform_time = None
            platform_window_legs.clear()

        if is_robot_fallen(data, roll_limit, pitch_limit):
            fell = True
            break

        step_once(controller, model, data, viewer, command)

        if args.verbose_every > 0.0 and data.time - last_print >= args.verbose_every:
            print_status(
                data,
                model,
                prefix="    ",
                target_yaw_rad=target_yaw,
                block_xy=target_block_xy,
            )
            last_print = data.time

    block_final_pos, block_final_quat, _ = get_free_body_state(model, data, "test_block")
    final_pos, final_roll, final_pitch, final_yaw = robot_pose(data)
    final_yaw_error = normalize_angle(final_yaw - target_yaw)
    final_block_disp = float(np.linalg.norm(block_final_pos[:2] - target_block_xy))
    block_final_roll, block_final_pitch, block_final_yaw = quat_to_rpy(block_final_quat)
    final_block_tilt = max(abs(float(block_final_roll)), abs(float(block_final_pitch)))
    max_block_tilt = max(max_block_tilt, final_block_tilt)

    goal_success = success_block if args.goal == "block" else success_platform
    wall_time_s = time_module.perf_counter() - trial_wall_start
    yaw_ok = abs(np.degrees(final_yaw_error)) <= args.success_yaw_limit_deg
    if args.goal == "block":
        final_edge_margin = support_edge_margin(
            final_pos[:2],
            block_final_pos[:2],
            active_block_half_size,
            block_final_yaw,
        )
        goal_support_legs = block_support_legs_at_success
        goal_center_x = float(block_final_pos[0])
    else:
        final_edge_margin = support_edge_margin(
            final_pos[:2],
            PLATFORM_CENTER,
            PLATFORM_HALF_SIZE,
        )
        goal_support_legs = platform_support_legs_at_success
        goal_center_x = float(PLATFORM_CENTER[0])
    edge_ok = final_edge_margin >= args.success_edge_margin
    final_attitude_ok = (
        abs(final_roll) <= np.radians(args.success_roll_limit_deg)
        and abs(final_pitch) <= np.radians(args.success_pitch_limit_deg)
    )
    block_rocked = bool(
        args.block_enabled
        and max_block_tilt > np.radians(args.block_tip_threshold_deg)
    )
    block_toppled = bool(
        args.block_enabled
        and max_block_tilt > np.radians(args.block_topple_threshold_deg)
    )
    block_final_tipped = bool(
        args.block_enabled
        and final_block_tilt > np.radians(args.block_tip_threshold_deg)
    )
    block_final_shifted = bool(
        args.block_enabled
        and final_block_disp > args.block_slide_threshold
    )
    block_stable = (not args.block_enabled) or (
        max_block_disp <= args.block_slide_threshold
        and max_block_tilt <= np.radians(args.block_tip_threshold_deg)
    )
    full_support_ok = goal_support_legs == len(LEG_CALF_BODIES)
    foot_entered_gap = bool(gap_contact_legs)
    bridge_used = (not args.require_block_use) or (
        args.block_enabled
        and len(block_contact_legs_seen) >= args.min_block_contact_legs
    )
    continuation_success = (
        goal_success
        and yaw_ok
        and edge_ok
        and final_attitude_ok
        and full_support_ok
        and bridge_used
    )
    usable_success = continuation_success and block_stable

    if usable_success:
        outcome = "success"
        failure_mode = "none"
    elif goal_success:
        outcome = "physical_success_only"
        if not bridge_used:
            failure_mode = "bridge_not_used"
        elif args.block_enabled and max_block_tilt > np.radians(args.block_tip_threshold_deg):
            failure_mode = "block_tipped"
        elif args.block_enabled and max_block_disp > args.block_slide_threshold:
            failure_mode = "block_slid"
        elif not full_support_ok:
            failure_mode = "partial_support"
        elif not edge_ok:
            failure_mode = "unsafe_edge_margin"
        elif not final_attitude_ok:
            failure_mode = "bad_final_attitude"
        else:
            failure_mode = "bad_final_yaw"
    else:
        outcome = "failure"
        if wall_time_timeout:
            failure_mode = "wall_time_timeout"
        elif fell:
            failure_mode = "robot_fell"
        elif args.block_enabled and max_block_tilt > np.radians(args.block_tip_threshold_deg):
            failure_mode = "block_tipped"
        elif args.block_enabled and max_block_disp > args.block_slide_threshold:
            failure_mode = "block_slid"
        elif args.require_block_use and not bridge_used:
            failure_mode = "bridge_not_used"
        elif args.block_enabled and not success_block and max_body_z < args.on_block_min_z:
            failure_mode = "never_climbed"
        elif args.block_enabled and success_block and args.goal == "platform":
            failure_mode = "block_ok_platform_failed"
        elif max_block_support_legs > 0 or max_platform_support_legs > 0:
            failure_mode = "partial_support_or_edge_state"
        elif args.block_enabled and foot_entered_gap:
            failure_mode = "foot_entered_gap"
        elif not args.block_enabled:
            failure_mode = "platform_not_reached"
        else:
            failure_mode = "timeout_or_policy_drift"

    observed_friction_min = (
        float(contact_friction_stats["min"])
        if contact_friction_stats["count"] > 0
        else np.nan
    )
    observed_friction_max = (
        float(contact_friction_stats["max"])
        if contact_friction_stats["count"] > 0
        else np.nan
    )
    contact_values = contact_diagnostics.csv_values()
    seam_opening = (
        effective_max_seam_opening(args.block_side, placement_gap, block_yaw_deg)
        if args.block_enabled
        else 0.0
    )

    metrics = TrialMetrics(
        trial_index=trial + 1,
        seed=args.seed,
        outcome=outcome,
        failure_mode=failure_mode,
        goal=args.goal,
        success_block=success_block,
        success_platform=success_platform,
        success_time=success_time,
        sim_time=float(data.time - start_time),
        wall_time_s=float(wall_time_s),
        wall_time_timeout=wall_time_timeout,
        friction=sampled_friction,
        floor_friction=floor_friction,
        block_friction=block_friction,
        platform_friction=platform_friction,
        contact_friction_samples=int(contact_friction_stats["count"]),
        observed_contact_friction_min=observed_friction_min,
        observed_contact_friction_max=observed_friction_max,
        block_mass=sampled_block_mass,
        block_enabled=args.block_enabled,
        block_side_m=args.block_side,
        block_height_m=args.block_height,
        block_density_kg_m3=sampled_block_mass / (args.block_side ** 2 * args.block_height),
        require_block_use=args.require_block_use,
        bridge_used=bridge_used,
        block_contact_legs=";".join(sorted(block_contact_legs_seen)),
        block_contact_leg_count=len(block_contact_legs_seen),
        condition_id=args.condition_id,
        block_x=float(block_xy[0]),
        block_y=float(block_xy[1]),
        block_yaw_deg=float(block_yaw_deg),
        placement_dx=placement_dx,
        nominal_placement_gap=nominal_placement_gap,
        placement_gap=placement_gap,
        initial_block_platform_contact_dist=float(initial_contact_dist),
        start_x=args.start_x,
        start_y=args.start_y,
        robot_yaw_deg=float(np.degrees(robot_yaw)),
        approach_yaw_offset_deg=sampled_approach_yaw_offset,
        approach_yaw_noise_sample_deg=float(approach_yaw_noise),
        approach_yaw_sampling=approach_yaw_sampling,
        command_speed=args.speed,
        max_body_z=float(max_body_z),
        min_body_z=float(min_body_z),
        max_abs_roll_deg=float(np.degrees(max_abs_roll)),
        max_abs_pitch_deg=float(np.degrees(max_abs_pitch)),
        max_block_xy_disp=max_block_disp,
        final_block_xy_disp=final_block_disp,
        max_block_speed=max_block_speed,
        max_block_tilt_deg=float(np.degrees(max_block_tilt)),
        final_block_tilt_deg=float(np.degrees(final_block_tilt)),
        block_rocked=block_rocked,
        block_toppled=block_toppled,
        block_final_tipped=block_final_tipped,
        block_final_shifted=block_final_shifted,
        final_robot_x=float(final_pos[0]),
        final_robot_y=float(final_pos[1]),
        final_robot_z=float(final_pos[2]),
        final_robot_yaw_deg=float(np.degrees(final_yaw)),
        target_yaw_deg=args.target_yaw_deg,
        final_yaw_error_deg=float(np.degrees(final_yaw_error)),
        max_abs_yaw_error_deg=float(np.degrees(max_abs_yaw_error)),
        yaw_at_block_success_deg=float(np.degrees(yaw_at_block_success)) if not np.isnan(yaw_at_block_success) else np.nan,
        yaw_error_at_block_success_deg=float(np.degrees(yaw_error_at_block_success)) if not np.isnan(yaw_error_at_block_success) else np.nan,
        yaw_ok=yaw_ok,
        edge_ok=edge_ok,
        final_attitude_ok=final_attitude_ok,
        block_stable=block_stable,
        continuation_success=continuation_success,
        full_support_ok=full_support_ok,
        foot_entered_gap=foot_entered_gap,
        gap_contact_legs=";".join(sorted(gap_contact_legs)),
        usable_success=usable_success,
        final_lateral_offset=float(final_pos[0] - goal_center_x),
        final_edge_margin=final_edge_margin,
        max_block_support_legs=max_block_support_legs,
        max_platform_support_legs=max_platform_support_legs,
        platform_top_z=args.platform_top_z,
        effective_max_seam_opening_m=seam_opening,
        **contact_values,
    )
    append_csv(args.csv, metrics)

    print_status(data, model, prefix="  final ", target_yaw_rad=target_yaw, block_xy=target_block_xy)
    print(
        "RESULT "
        f"outcome={metrics.outcome} failure_mode={metrics.failure_mode} "
        f"success_block={metrics.success_block} success_platform={metrics.success_platform} "
        f"continuation_success={metrics.continuation_success} usable_success={metrics.usable_success} "
        f"yaw_ok={metrics.yaw_ok} "
        f"edge_ok={metrics.edge_ok} full_support_ok={metrics.full_support_ok} "
        f"foot_entered_gap={metrics.foot_entered_gap} "
        f"wall_time={metrics.wall_time_s:.2f}s "
        f"wall_timeout={metrics.wall_time_timeout} "
        f"final_yaw={metrics.final_robot_yaw_deg:.1f}deg "
        f"yaw_err={metrics.final_yaw_error_deg:.1f}deg "
        f"max_yaw_err={metrics.max_abs_yaw_error_deg:.1f}deg "
        f"lateral_x={metrics.final_lateral_offset:.2f}m "
        f"edge_margin={metrics.final_edge_margin:.2f}m "
        f"support_legs={goal_support_legs}/4 "
        f"max_block_support_legs={metrics.max_block_support_legs}/4 "
        f"block_disp={metrics.final_block_xy_disp:.3f}m "
        f"max_block_disp={metrics.max_block_xy_disp:.3f}m "
        f"block_tilt={metrics.final_block_tilt_deg:.1f}/{metrics.max_block_tilt_deg:.1f}deg "
        f"max_body_z={metrics.max_body_z:.3f}m "
        f"seam_opening={metrics.effective_max_seam_opening_m:.3f}m"
    )
    print(
        "  calf contact diagnostics: "
        f"block_samples={metrics.calf_block_contact_samples}, "
        f"platform_samples={metrics.calf_platform_contact_samples}, "
        f"penetration_block/platform="
        f"{metrics.max_calf_block_penetration_m:.4f}/"
        f"{metrics.max_calf_platform_penetration_m:.4f}m, "
        f"normal_force_block/platform="
        f"{metrics.max_calf_block_normal_force_n:.1f}/"
        f"{metrics.max_calf_platform_normal_force_n:.1f}N, "
        f"max_abs_qacc={metrics.max_abs_qacc:.1f}"
    )
    if metrics.foot_entered_gap:
        print(f"  gap-contact legs: {metrics.gap_contact_legs}")
    print(
        "  observed active-contact sliding friction: "
        f"min={metrics.observed_contact_friction_min:.3f}, "
        f"max={metrics.observed_contact_friction_max:.3f}, "
        f"samples={metrics.contact_friction_samples}"
    )
    if args.csv:
        print(f"  wrote trial row to {args.csv}")
    return metrics


def wilson_interval(successes, total, z=1.96):
    if total <= 0:
        return np.nan, np.nan
    rate = successes / total
    denominator = 1.0 + z * z / total
    center = (rate + z * z / (2.0 * total)) / denominator
    radius = z * np.sqrt(rate * (1.0 - rate) / total + z * z / (4.0 * total * total)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def print_batch_summary(metrics):
    total = len(metrics)
    physical_successes = sum(
        metric.success_block if metric.goal == "block" else metric.success_platform
        for metric in metrics
    )
    usable_successes = sum(metric.usable_success for metric in metrics)
    physical_low, physical_high = wilson_interval(physical_successes, total)
    usable_low, usable_high = wilson_interval(usable_successes, total)
    failure_counts = Counter(metric.failure_mode for metric in metrics)

    print("\nBATCH SUMMARY")
    print(
        f"  physical goal success: {physical_successes}/{total} "
        f"({100.0 * physical_successes / total:.1f}%, "
        f"95% CI {100.0 * physical_low:.1f}-{100.0 * physical_high:.1f}%)"
    )
    print(
        f"  continuation-ready success: {usable_successes}/{total} "
        f"({100.0 * usable_successes / total:.1f}%, "
        f"95% CI {100.0 * usable_low:.1f}-{100.0 * usable_high:.1f}%)"
    )
    print(
        "  failure modes: "
        + ", ".join(f"{name}={count}" for name, count in sorted(failure_counts.items()))
    )

    if any(
        metric.approach_yaw_sampling == "balanced_paired_uniform"
        for metric in metrics
    ):
        print("  balanced approach-yaw breakdown:")
        for sign_name, predicate in (
            ("negative", lambda value: value < 0.0),
            ("positive", lambda value: value > 0.0),
        ):
            group = [
                metric
                for metric in metrics
                if predicate(metric.approach_yaw_noise_sample_deg)
            ]
            group_physical = sum(
                metric.success_block if metric.goal == "block" else metric.success_platform
                for metric in group
            )
            group_usable = sum(metric.usable_success for metric in group)
            print(
                f"    {sign_name}: physical={group_physical}/{len(group)}, "
                f"continuation-ready={group_usable}/{len(group)}"
            )


def run_trials(controller, model, data, viewer, args, progress_callback=None):
    has_randomization = any(
        (
            args.friction_range is not None,
            args.block_mass_range is not None,
            args.noise_xy > 0.0,
            args.noise_yaw_deg > 0.0,
            args.approach_yaw_noise_deg > 0.0,
        )
    )
    if args.num_trials > 1 and not has_randomization:
        print(
            "WARNING: no randomized parameter is enabled; deterministic trials "
            "should repeat the same trajectory."
        )

    balanced_approach_yaw_noises = None
    if args.balanced_approach_yaw:
        balanced_approach_yaw_noises = balanced_signed_samples(
            args.seed,
            args.approach_yaw_noise_deg,
            args.num_trials,
        )
        print(
            "BALANCED APPROACH-YAW SCHEDULE: "
            f"{args.num_trials // 2} positive / {args.num_trials // 2} negative "
            "paired samples"
        )

    metrics = []
    for trial in range(args.num_trials):
        if trial > 0:
            mujoco.mj_resetData(model, data)
        # MuJoCo state and controller/policy history must start from the same
        # initial condition in every trial. Without this reset, last_action,
        # the policy-update decimation phase, PD targets, and any stateful
        # TorchScript policy history leak across batch trials.
        controller.reset()
        trial_args = copy.copy(args)
        trial_args.seed = args.seed + trial
        if balanced_approach_yaw_noises is not None:
            trial_args.forced_approach_yaw_noise_deg = float(
                balanced_approach_yaw_noises[trial]
            )
        if progress_callback is not None:
            progress_callback("start", trial + 1, args.num_trials, trial_args.seed, None)
        metric = run_trial(controller, model, data, viewer, trial_args, trial)
        metrics.append(metric)
        if progress_callback is not None:
            progress_callback("done", trial + 1, args.num_trials, trial_args.seed, metric)
        if not viewer_is_running(viewer):
            break

    if len(metrics) > 1:
        print_batch_summary(metrics)
    return metrics


def main():
    args = build_parser().parse_args()
    validate_args(args)
    controller = create_go2_controller(
        repo_path=GO2_RL_GYM_ROOT,
        policy_name=args.policy,
        task="mujoco",
        ang_vel_frame=args.ang_vel_frame,
    )
    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    configure_scene_geometry(model, data, args)

    if args.no_viewer:
        run_trials(controller, model, data, None, args)
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = 1
            viewer.cam.distance = 4.5
            time_module.sleep(0.5)
            run_trials(controller, model, data, viewer, args)
            print("\nViewer left open with physics paused at the final state.")
            while viewer.is_running():
                viewer.sync()
                time_module.sleep(0.02)


if __name__ == "__main__":
    main()
