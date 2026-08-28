"""Reviewer-facing H=5 transport sequence with 0.4 m movable blocks.

This is an independent copy of the previously successful sequence, with the
graph unit changed from 9 cm to 15 cm and movable footprints changed from
0.8 m to 0.4 m. Fixed surfaces extend only toward bridge seams, so shrinking
the blocks does not create geometric gaps.

All three color-coded blocks start visibly at their original source poses.  For
each transport, the robot first approaches the source, the viewer freezes for
one second while the block disappears, the robot walks to the destination, and
the viewer freezes again while the block appears in front of it.  Viewer
freezes never advance MuJoCo physics or the policy state.  A capacity-one
carried-block state is enforced: a second block cannot disappear until the
currently carried block is placed at a task pose or set down at a visible
staging pose.  Five moves to task poses count as H=5 placements; visible
staging events do not increment H. For the reused orange block, the robot turns
on the ground before placement, completes the capacity-one storage handoff,
returns to a longer west run-up, and then crosses the movable block and plane1
in one straight gait; it never turns on that 0.4 m free body.

The outer loop only generates velocity commands for the existing policy:
cmd = [vx_body, vy_body, wz]. It does not directly control robot joints or
teleport the robot after initialization.
"""

import argparse
import os
import sys
import time as time_module
from dataclasses import dataclass, replace
from typing import Optional

import mujoco
import mujoco.viewer
import numpy as np

GO2_RL_GYM_ROOT = os.path.join(os.path.dirname(__file__), "go2_rl_gym")
sys.path.insert(0, GO2_RL_GYM_ROOT)
from Go2RLController import create_go2_controller

SIM_DT = 0.002
ARENA_XML_NAME = "arena_h5_reviewer_15cm_04m.xml"
HORIZON_PLACEMENTS = 5
SOURCE_PREVIEW_SECONDS = 2.0
REVIEWER_EVENT_SECONDS = 1.0
GRAPH_UNIT_HEIGHT = 0.15
LOW_BLOCK_HALF_HEIGHT = GRAPH_UNIT_HEIGHT / 2.0
HIGH_BLOCK_HALF_HEIGHT = GRAPH_UNIT_HEIGHT
MOVABLE_BLOCK_HALF_SIZE = 0.20
PHASE9_STRAIGHT_SPEED = 1.00

BLOCK2_SPAWN_CENTER = np.array([0.0, -1.0], dtype=float)
BLOCK2_SOURCE_POS = np.array(
    [BLOCK2_SPAWN_CENTER[0], BLOCK2_SPAWN_CENTER[1], LOW_BLOCK_HALF_HEIGHT],
    dtype=float,
)
BLOCK2_TELEPORT_CENTER = np.array([0.9, -0.4], dtype=float)
BLOCK2_HALF_SIZE = MOVABLE_BLOCK_HALF_SIZE
BLOCK2_CENTER_Z = LOW_BLOCK_HALF_HEIGHT
BLOCK2_TOP_Z = GRAPH_UNIT_HEIGHT
BLOCK2_FRONT_EDGE_Y = BLOCK2_TELEPORT_CENTER[1] - BLOCK2_HALF_SIZE
BLOCK2_REAR_EDGE_Y = BLOCK2_TELEPORT_CENTER[1] + BLOCK2_HALF_SIZE
ON_BLOCK_MIN_BODY_Z = BLOCK2_TOP_Z + 0.21
ON_BLOCK_CORRIDOR_HALF_WIDTH = BLOCK2_HALF_SIZE + 0.35

PLANE1_CENTER = np.array([1.90, 1.10], dtype=float)
PLANE1_HALF_SIZE = np.array([1.60, 1.30], dtype=float)
PLANE1_FRONT_EDGE_Y = PLANE1_CENTER[1] - PLANE1_HALF_SIZE[1]
PLANE1_TOP_Z = 2.0 * GRAPH_UNIT_HEIGHT
ON_PLANE1_MIN_BODY_Z = PLANE1_TOP_Z + 0.22

PLANE3_CENTER = np.array([3.1, 0.50], dtype=float)
PLANE3_HALF_SIZE = np.array([0.4, 0.50], dtype=float)
PLANE3_LEFT_EDGE_X = PLANE3_CENTER[0] - PLANE3_HALF_SIZE[0]
PLANE3_TOP_Z = 3.0 * GRAPH_UNIT_HEIGHT
ON_PLANE3_MIN_BODY_Z = PLANE3_TOP_Z + 0.23

PLANE4_CENTER = np.array([3.1, 1.90], dtype=float)
PLANE4_HALF_SIZE = np.array([0.4, 0.50], dtype=float)
PLANE4_FRONT_EDGE_Y = PLANE4_CENTER[1] - PLANE4_HALF_SIZE[1]
PLANE4_TOP_Z = 5.0 * GRAPH_UNIT_HEIGHT
ON_PLANE4_MIN_BODY_Z = PLANE4_TOP_Z + 0.21

PLANE2_CENTER = np.array([2.55, -2.0], dtype=float)
PLANE2_HALF_SIZE = np.array([1.45, 1.0], dtype=float)
PLANE2_TOP_Z = 2.0 * GRAPH_UNIT_HEIGHT
ON_PLANE2_MIN_BODY_Z = PLANE2_TOP_Z + 0.24

PLANE5_CENTER = np.array([3.10, -1.8], dtype=float)
PLANE5_HALF_SIZE = np.array([0.90, 0.8], dtype=float)
PLANE5_LEFT_EDGE_X = PLANE5_CENTER[0] - PLANE5_HALF_SIZE[0]
PLANE5_TOP_Z = 4.0 * GRAPH_UNIT_HEIGHT
ON_PLANE5_MIN_BODY_Z = PLANE5_TOP_Z + 0.22

BLOCK2_PLANE2_TELEPORT_POS = np.array(
    [2.0, -2.0, PLANE2_TOP_Z + LOW_BLOCK_HALF_HEIGHT],
    dtype=float,
)
BLOCK3_HALF_HEIGHT = HIGH_BLOCK_HALF_HEIGHT
BLOCK3_SOURCE_POS = np.array([3.6, -1.4, PLANE5_TOP_Z + BLOCK3_HALF_HEIGHT], dtype=float)
BLOCK3_GROUND_TELEPORT_POS = np.array([-0.70, -2.10, BLOCK3_HALF_HEIGHT], dtype=float)
BLOCK3_PLANE1_TELEPORT_POS = np.array([3.1, 1.2, PLANE1_TOP_Z + BLOCK3_HALF_HEIGHT], dtype=float)

BLOCK1_TELEPORT_CENTER = np.array([0.9, -2.0], dtype=float)
BLOCK1_HALF_SIZE = MOVABLE_BLOCK_HALF_SIZE
BLOCK1_HALF_HEIGHT = LOW_BLOCK_HALF_HEIGHT
BLOCK1_GROUND_TELEPORT_CENTER = np.array([0.1, 1.1], dtype=float)
BLOCK1_SOURCE_POS = np.array([1.7, 1.0, PLANE1_TOP_Z + BLOCK1_HALF_HEIGHT], dtype=float)
BLOCK1_CENTER_Z = BLOCK1_HALF_HEIGHT
BLOCK1_TOP_Z = GRAPH_UNIT_HEIGHT
ON_BLOCK1_MIN_BODY_CLEARANCE = 0.26
ON_BLOCK1_CORRIDOR_HALF_WIDTH = BLOCK1_HALF_SIZE + 0.35

BLOCK_PARKING_POSES = {
    "block1": np.array([50.0, 0.0, BLOCK1_HALF_HEIGHT], dtype=float),
    "block2": np.array([55.0, 0.0, LOW_BLOCK_HALF_HEIGHT], dtype=float),
    "block3": np.array([60.0, 0.0, BLOCK3_HALF_HEIGHT], dtype=float),
}
BLOCK_HALF_XY = {
    "block1": BLOCK1_HALF_SIZE,
    "block2": BLOCK2_HALF_SIZE,
    "block3": MOVABLE_BLOCK_HALF_SIZE,
}

# Reviewer choreography waypoints.  These are stopping points for showing a
# pickup/placement; they do not alter any bridge seam or counted task pose.
BLOCK2_SOURCE_APPROACH_XY = np.array([0.0, -1.75], dtype=float)
BLOCK2_FIRST_PLACE_APPROACH_XY = np.array([0.90, -1.50], dtype=float)
BLOCK2_FIRST_PLACE_APPROACH_YAW_DEG = 90.0
BLOCK1_FIRST_PLACE_APPROACH_Y = -1.05
BLOCK3_SOURCE_APPROACH_XY = np.array([2.95, -1.98], dtype=float)
BLOCK3_NORTH_STORAGE_APPROACH_X = -1.00
# After picking blue block2 back up, go around the visible orange bridge on
# the ground, align east here, and cross orange block1 without turning on it.
BLOCK1_FIRST_BRIDGE_WEST_RUNUP_XY = np.array([-1.22, -2.00], dtype=float)
# West-side staging used to show the orange placement before the storage
# handoff.  The actual straight bridge run starts from BLOCK1_FINAL_RUNUP_X/Y.
BLOCK1_SECOND_PLACE_WEST_X = -1.25
# The east-alignment gait turn drifts about +0.20 m in world Y.  Stage south
# of the bridge centerline so the completed turn lands near y=1.10.
BLOCK1_SECOND_PLACE_WEST_Y = 0.90
BLOCK1_SECOND_PLACE_APPROACH_XY = np.array([-0.75, 1.10], dtype=float)
# The storage return approaches this waypoint from the north and enters its
# 0.10 m gate at roughly y=1.15.  The final east turn drifts back to y=1.10,
# aligning the straight crossing with block1's physical centerline.
BLOCK1_FINAL_RUNUP_X = -1.65
BLOCK1_FINAL_RUNUP_Y = 1.15
BLOCK2_REUSE_PICKUP_Y = -1.15
BLOCK1_REUSE_PICKUP_XY = np.array([0.15, -2.10], dtype=float)
BLOCK3_NORTH_STORAGE_APPROACH_Y = 1.35
BLOCK3_NORTH_STORAGE_POS = np.array([-1.00, 2.10, BLOCK3_HALF_HEIGHT], dtype=float)

BLOCK_DISPLAY_NAMES = {
    "block1": "ORANGE BLOCK1",
    "block2": "BLUE BLOCK2",
    "block3": "MAGENTA BLOCK3",
}


@dataclass(frozen=True)
class SequenceConfig:
    approach_speed: float = 1.0
    approach_gap: float = 0.75
    approach_tolerance: float = 0.12
    approach_y_tolerance: float = 0.06
    # Brittle but tested: 0.25 climbs, 0.24 can fail.
    approach_x_tolerance: float = 0.25
    climb_speed: float = 1.0
    plane1_speed: float = 1.0
    plane1_vy: float = 0.0
    plane1_goal_offset: float = 0.90
    plane1_deep_walk_time: float = 0.40
    plane1_turn_vx: float = 0.10
    plane1_turn_speed: float = 1.8
    plane1_return_after_turn: bool = False
    plane1_return_y_offset: float = 0.45
    plane1_return_speed: float = 0.65
    plane1_return_x_tolerance: float = 0.08
    plane1_return_y_tolerance: float = 0.12
    plane1_return_timeout: float = 5.0
    plane1_return_align_yaw: bool = False
    plane1_return_align_vx: float = 0.0
    plane1_return_align_speed: float = 5.0
    plane1_return_align_tolerance: float = 4.0
    plane1_return_align_timeout: float = 4.0
    block1_speed: float = 0.9
    block1_goal_offset: float = 0.28
    block1_drop_z: float = BLOCK1_CENTER_Z
    block1_turn_direction: float = -1.0
    after_block1_turn_yaw_deg: float = 0.0
    after_block1_turn_direction: float = 1.0
    after_block1_turn_vx: float = 0.08
    after_block1_turn_speed: float = 2.0
    after_block1_turn_tolerance: float = 3.0
    after_block1_exit_zero_wz: bool = False
    after_block1_climb_time: float = 8.0
    after_block1_climb_speed: float = 0.9
    plane2_goal_offset: float = 0.45
    plane2_continue_time: float = 6.0
    plane2_continue_speed: float = 0.5
    plane5_goal_offset: float = 0.40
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
    ground_block1_min_body_z: float = BLOCK1_TOP_Z + ON_BLOCK1_MIN_BODY_CLEARANCE
    ground_after_block1_turn_yaw_deg: float = 0.0
    ground_after_block1_turn_direction: float = -1.0
    ground_after_block1_turn_vx: float = 0.0
    ground_after_block1_turn_speed: float = 5.0
    ground_after_block1_turn_tolerance: float = 1.0
    ground_after_block1_turn_timeout: float = 6.0
    ground_after_block1_climb_speed: float = 1.0
    ground_after_block1_climb_time: float = 6.0
    ground_after_block1_plane1_goal_offset: float = 0.45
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
    plane4_goal_offset: float = 0.28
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
    teleport_drop_z: float = BLOCK2_CENTER_Z
    teleport_visual_drop_extra_z: float = 0.0
    initial_block2_visual_drop_extra_z: float = 0.0
    block1_plane1_visual_drop_extra_z: float = 0.0
    block2_plane2_visual_drop_extra_z: float = 0.0
    drop_settle_time: float = 0.85
    drop_wait_vx: float = 1.0
    drop_settle_speed: float = 0.08
    drop_settle_z_tolerance: float = 0.012
    block_detach_timeout: float = 1.50
    block_detach_clear_hold: float = 0.10
    placement_xy_clearance: float = 0.35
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


@dataclass
class SequenceRunState:
    placements: int = 0
    failed_phase: str = ""
    carried_body: Optional[str] = None

    def pickup(self, body_name):
        if self.carried_body is not None:
            raise RuntimeError(
                f"Capacity-one carry violation: cannot pick up {body_name} while "
                f"carrying {self.carried_body}."
            )
        self.carried_body = body_name

    def set_down(self, body_name):
        if self.carried_body != body_name:
            raise RuntimeError(
                f"Cannot set down {body_name}: carried block is {self.carried_body!r}."
            )
        self.carried_body = None

    def place(self, body_name, expected_index):
        if self.carried_body != body_name:
            raise RuntimeError(
                f"Cannot place {body_name}: carried block is {self.carried_body!r}."
            )
        if expected_index != self.placements + 1:
            raise RuntimeError(
                f"Placement order mismatch: expected {self.placements + 1}, "
                f"got {expected_index}."
            )
        self.carried_body = None
        self.placements = expected_index


def print_carry_state(run_state):
    if run_state.carried_body is None:
        print("  CARRY: EMPTY (0/1)")
        return
    display_name = BLOCK_DISPLAY_NAMES.get(
        run_state.carried_body,
        run_state.carried_body.upper(),
    )
    print(f"  CARRY: {display_name} (1/1)")


CFG = SequenceConfig()


def select_sequence_config(base_cfg, policy_name, profile):
    if profile == "auto":
        profile = "robotlab" if "robotlab" in policy_name.lower() or "v3.3" in policy_name.lower() else "default"

    if profile == "default":
        return base_cfg, profile
    if profile == "robotlab":
        return replace(
            base_cfg,
            # Fixed platforms grow only toward their bridge seams.  Compensate
            # the edge-relative offsets so the successful 0.6 m world-space
            # approach/waypoints stay unchanged in this 0.4 m variant.
            approach_gap=0.95,
            approach_speed=0.8,
            # H=1's tested 0.4 m straight-through condition used 0.9 m/s.
            climb_speed=0.9,
            plane1_speed=0.9,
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
            pre_climb_abort_margin=0.45,
            plane1_turn_vx=0.10,
            plane1_turn_speed=5.00,
            plane1_goal_offset=1.00,
            plane1_return_after_turn=True,
            plane1_return_y_offset=0.55,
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
            # Phase 8 intentionally stops near the west side of plane2 so the
            # carried blue block can be placed nearby before the next bridge.
            plane2_goal_offset=0.15,
            plane2_continue_speed=0.9,
            plane5_goal_offset=0.65,
            # Keep bridges 2 and 3 on one continuous eastbound centerline.
            # The old -1.80 lane was exactly the block's lateral edge after
            # resizing, while a late shift to -2.10 destabilized the gait.
            plane5_entry_y=-2.0,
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
            # Leave enough room for the still-visible orange bridge at x=0.9
            # and the temporary magenta set-down at x=-0.7.
            ground_turn_x=0.1,
            ground_turn_max_body_z=0.36,
            ground_turn_yaw_deg=90.0,
            ground_turn_direction=-1.0,
            ground_turn_vx=0.0,
            ground_turn_speed=5.0,
            ground_turn_tolerance=1.0,
            ground_turn_timeout=6.0,
            ground_block1_center_x=0.10,
            ground_block1_center_y=1.10,
            ground_forward_speed=0.9,
            ground_forward_time=5.0,
            ground_block1_goal_offset=0.20,
            ground_block1_min_body_z=ON_BLOCK_MIN_BODY_Z,
            ground_after_block1_turn_yaw_deg=0.0,
            ground_after_block1_turn_direction=-1.0,
            ground_after_block1_turn_vx=-0.06,
            ground_after_block1_turn_speed=5.0,
            ground_after_block1_turn_tolerance=1.0,
            ground_after_block1_turn_timeout=6.0,
            ground_after_block1_climb_speed=1.0,
            ground_after_block1_climb_time=6.0,
            ground_after_block1_plane1_goal_offset=0.55,
            ground_after_block1_plane1_extra_offset=0.20,
            ground_turn_teleport_block3=True,
            plane1_to_plane3_lane_x=1.30,
            plane1_to_plane3_lane_y=0.45,
            plane1_to_plane3_lane_speed=0.65,
            plane1_to_plane3_lane_yaw_deg=0.0,
            plane1_to_plane3_lane_yaw_kp=0.80,
            plane1_to_plane3_lane_wz_limit=0.60,
            # Phase 18 only reaches the wide-plane lane. Phase 18A then
            # blends that coherent lane command into the straight run-up.
            plane1_to_plane3_lane_yaw_tolerance=30.0,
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
            plane4_climb_speed=0.9,
            plane4_climb_timeout=6.0,
            plane4_goal_offset=0.38,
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
            teleport_visual_drop_extra_z=0.0,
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


def quat_to_rpy(q):
    qw, qx, qy, qz = q
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
    return roll, pitch, get_yaw_from_quat(q)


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


def x_centerline_yaw_command(
    target_y,
    speed,
    target_yaw,
    lateral_kp,
    lateral_limit,
    yaw_kp,
    wz_limit,
):
    """Move along +world-X while coherently correcting Y and heading."""

    def command(data):
        y_err = target_y - data.qpos[1]
        yaw = get_yaw_from_quat(data.qpos[3:7])
        yaw_err = normalize_angle(target_yaw - yaw)
        world_vx = speed
        world_vy = float(np.clip(y_err * lateral_kp, -lateral_limit, lateral_limit))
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


def visual_wall_pause(viewer, seconds, label):
    """Freeze only wall time; never advance physics or policy state."""
    if viewer is None or seconds <= 0.0:
        return True
    deadline = time_module.perf_counter() + seconds
    while time_module.perf_counter() < deadline:
        if not viewer.is_running():
            return False
        viewer.sync()
        remaining = deadline - time_module.perf_counter()
        time_module.sleep(min(0.02, max(0.0, remaining)))
    return True


def reviewer_transport_event(viewer, label, action, seconds=REVIEWER_EVENT_SECONDS):
    """Show a one-second frozen pickup/place, with the state change midway."""
    if viewer is None:
        return bool(action())
    half = max(0.0, seconds) / 2.0
    if not visual_wall_pause(viewer, half, f"{label} (before)"):
        return False
    if not action():
        return False
    return visual_wall_pause(viewer, half, f"{label} (after)")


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
    data.qacc_warmstart[vadr:vadr + 6] = 0.0
    return True


def relocate_free_body(model, data, viewer, body_name, pos, yaw_rad=0.0):
    """Move a free body in one control-boundary event and refresh contacts."""
    if not set_free_body_pose(model, data, body_name, pos, yaw_rad=yaw_rad):
        return False
    mujoco.mj_forward(model, data)
    sync_viewer(viewer)
    return True


def body_descends_from(model, body_id, ancestor_id):
    body_id = int(body_id)
    ancestor_id = int(ancestor_id)
    while body_id > 0:
        if body_id == ancestor_id:
            return True
        parent_id = int(model.body_parentid[body_id])
        if parent_id == body_id:
            break
        body_id = parent_id
    return body_id == ancestor_id


def free_body_touches_robot(model, data, body_name):
    """Return True for an active contact between a movable body and the Go2."""
    block_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    robot_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    if block_body_id < 0 or robot_body_id < 0:
        raise ValueError(f"Missing body while checking robot contact with {body_name}")

    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        if int(contact.efc_address) < 0:
            continue
        body1 = int(model.geom_bodyid[int(contact.geom1)])
        body2 = int(model.geom_bodyid[int(contact.geom2)])
        block_is_1 = body_descends_from(model, body1, block_body_id)
        block_is_2 = body_descends_from(model, body2, block_body_id)
        robot_is_1 = body_descends_from(model, body1, robot_body_id)
        robot_is_2 = body_descends_from(model, body2, robot_body_id)
        if (block_is_1 and robot_is_2) or (block_is_2 and robot_is_1):
            return True
    return False


def target_is_clear_of_robot(data, body_name, target_pos, clearance):
    half_xy = BLOCK_HALF_XY[body_name]
    delta = np.abs(data.qpos[:2] - np.asarray(target_pos[:2], dtype=float))
    return bool(np.any(delta > half_xy + clearance))


def place_free_body(model, data, viewer, body_name, pos, cfg, run_state, placement_index):
    """Move a block from its source/parking pose and count the H=5 placement."""
    if run_state.carried_body != body_name:
        print(
            f"  Refusing placement {placement_index}/{HORIZON_PLACEMENTS}: "
            f"carried block is {run_state.carried_body!r}, not {body_name}."
        )
        return False
    if placement_index != run_state.placements + 1:
        print(
            f"  Refusing placement {placement_index}/{HORIZON_PLACEMENTS}: "
            f"next expected index is {run_state.placements + 1}."
        )
        return False
    if not target_is_clear_of_robot(data, body_name, pos, cfg.placement_xy_clearance):
        print(
            f"  Refusing placement {placement_index}/{HORIZON_PLACEMENTS}: "
            f"robot overlaps the {body_name} target footprint."
        )
        return False
    previous_pos, _ = get_free_body_state(model, data, body_name)
    if not relocate_free_body(model, data, viewer, body_name, pos):
        return False
    if free_body_touches_robot(model, data, body_name):
        print(
            f"  Refusing placement {placement_index}/{HORIZON_PLACEMENTS}: "
            f"{body_name} contacts the robot after appearing."
        )
        relocate_free_body(model, data, viewer, body_name, previous_pos)
        return False
    run_state.place(body_name, placement_index)
    print(
        f"  placement {placement_index}/{HORIZON_PLACEMENTS}: transported {body_name} "
        f"from ({previous_pos[0]:.2f}, {previous_pos[1]:.2f}, {previous_pos[2]:.3f}) "
        f"to ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.3f})"
    )
    print_carry_state(run_state)
    return True


def park_free_body(model, data, viewer, body_name, run_state):
    """Pick up one detached block into the capacity-one offstage carry slot."""
    if run_state.carried_body is not None:
        print(
            f"  Refusing to pick up {body_name}: already carrying "
            f"{run_state.carried_body}."
        )
        return False
    if free_body_touches_robot(model, data, body_name):
        print(f"  Refusing to park {body_name}: it still contacts the robot.")
        return False
    parking_pos = BLOCK_PARKING_POSES[body_name]
    if not relocate_free_body(model, data, viewer, body_name, parking_pos):
        return False
    run_state.pickup(body_name)
    print(
        f"  {body_name} moved to offstage carry pose "
        f"({parking_pos[0]:.1f}, {parking_pos[1]:.1f}, {parking_pos[2]:.3f}); "
        "capacity-one state updated"
    )
    print_carry_state(run_state)
    return True


def set_down_free_body(model, data, viewer, body_name, pos, cfg, run_state, label):
    """Put the carried block at a visible, uncounted staging pose."""
    if run_state.carried_body != body_name:
        print(
            f"  Refusing visible set-down of {body_name}: carried block is "
            f"{run_state.carried_body!r}."
        )
        return False
    if not target_is_clear_of_robot(data, body_name, pos, cfg.placement_xy_clearance):
        print(f"  Refusing visible set-down of {body_name}: target overlaps the robot.")
        return False
    previous_pos, _ = get_free_body_state(model, data, body_name)
    if not relocate_free_body(model, data, viewer, body_name, pos):
        return False
    if free_body_touches_robot(model, data, body_name):
        print(
            f"  Refusing visible set-down of {body_name}: it contacts the robot "
            "after appearing."
        )
        relocate_free_body(model, data, viewer, body_name, previous_pos)
        return False
    run_state.set_down(body_name)
    print(
        f"  visible staging: {body_name} moved from "
        f"({previous_pos[0]:.2f}, {previous_pos[1]:.2f}, {previous_pos[2]:.3f}) to "
        f"({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.3f}) [{label}]"
    )
    print_carry_state(run_state)
    return True


def wait_until_robot_detached(
    controller,
    model,
    data,
    viewer,
    body_name,
    command,
    cfg,
):
    """Keep a coherent gait until robot-block contact is clear for a short hold."""
    timeout_steps = max(1, int(cfg.block_detach_timeout / SIM_DT))
    clear_steps_needed = max(1, int(cfg.block_detach_clear_hold / SIM_DT))
    fixed_command = None if callable(command) else np.array(command, dtype=np.float32)
    clear_steps = 0
    print(
        f"  waiting to detach from {body_name}: timeout={cfg.block_detach_timeout:.2f}s, "
        f"clear_hold={cfg.block_detach_clear_hold:.2f}s"
    )
    for _ in range(timeout_steps):
        if not viewer_is_running(viewer):
            return False
        if free_body_touches_robot(model, data, body_name):
            clear_steps = 0
        else:
            clear_steps += 1
            if clear_steps >= clear_steps_needed:
                return True
        cmd = command(data) if fixed_command is None else fixed_command
        step_once(controller, model, data, viewer, cmd)
    print(f"  Could not safely detach from {body_name}; leaving it in place.")
    return False


def detach_and_park_free_body(
    controller,
    model,
    data,
    viewer,
    body_name,
    command,
    cfg,
    run_state,
):
    if not wait_until_robot_detached(
        controller,
        model,
        data,
        viewer,
        body_name,
        command,
        cfg,
    ):
        return False
    return park_free_body(model, data, viewer, body_name, run_state)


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
    return False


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


def turn_with_xy_hold(
    controller,
    model,
    data,
    viewer,
    target_yaw,
    target_xy,
    turn_speed,
    timeout_s,
    tolerance_deg,
    preferred_turn_direction,
    xy_kp=0.8,
    xy_speed_limit=0.18,
):
    """Turn while commanding a small world-frame correction toward target_xy."""
    direction = float(np.sign(preferred_turn_direction))
    if direction == 0.0:
        raise ValueError("turn_with_xy_hold requires a non-zero turn direction")
    target_xy = np.asarray(target_xy, dtype=float)
    tolerance = np.radians(tolerance_deg)
    start_time = data.time
    last_print = data.time
    last_cmd = np.zeros(3, dtype=np.float32)
    previous_yaw_err = None
    print(
        f"  Turn with XY hold: target_yaw={np.degrees(target_yaw):.1f} deg, "
        f"target_xy=({target_xy[0]:.2f}, {target_xy[1]:.2f}), "
        f"turn_speed={turn_speed:.2f}, xy_limit={xy_speed_limit:.2f}"
    )
    while viewer_is_running(viewer) and data.time - start_time < timeout_s:
        yaw = get_yaw_from_quat(data.qpos[3:7])
        yaw_err = normalize_angle(target_yaw - yaw)
        if abs(yaw_err) <= tolerance:
            print_status(data, prefix="  turn done ")
            return True, last_cmd
        if (
            previous_yaw_err is not None
            and previous_yaw_err * direction > 0.0
            and yaw_err * direction < 0.0
        ):
            print_status(data, prefix="  turn crossed target ")
            return True, last_cmd

        world_xy = np.clip(
            (target_xy - data.qpos[:2]) * xy_kp,
            -xy_speed_limit,
            xy_speed_limit,
        )
        body_xy = world_xy_velocity_to_body(yaw, world_xy[0], world_xy[1])
        last_cmd = np.array(
            [body_xy[0], body_xy[1], direction * turn_speed],
            dtype=np.float32,
        )
        step_once(controller, model, data, viewer, last_cmd)
        if data.time - last_print >= 0.20:
            print(
                f"    yaw_err={np.degrees(yaw_err):.1f} deg, "
                f"xy_err=({target_xy[0] - data.qpos[0]:.2f}, "
                f"{target_xy[1] - data.qpos[1]:.2f}), "
                f"cmd=({last_cmd[0]:.2f}, {last_cmd[1]:.2f}, {last_cmd[2]:.2f})",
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


def is_on_or_past_block2(model, data):
    x, y, z = data.qpos[:3]
    block_pos, _ = get_free_body_state(model, data, "block2")
    if block_pos is None:
        block_pos = block2_pose(BLOCK2_TELEPORT_CENTER)
    block_front_y = block_pos[1] - BLOCK2_HALF_SIZE
    block_rear_y = block_pos[1] + BLOCK2_HALF_SIZE
    block_top_z = block_pos[2] + LOW_BLOCK_HALF_HEIGHT
    near_x = abs(x - block_pos[0]) <= ON_BLOCK_CORRIDOR_HALF_WIDTH
    reached_front_edge = y >= block_front_y + 0.05
    not_way_past = y <= block_rear_y + 0.45
    not_collapsed = z >= block_top_z + 0.21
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


def is_on_or_past_ground_block1_from_west(data, block_xy, goal_offset, min_body_z):
    """Recognize straight west-to-east traversal using the commanded bridge pose."""
    x, y, z = data.qpos[:3]
    block_xy = np.asarray(block_xy, dtype=float)
    within_y = abs(y - block_xy[1]) <= ON_BLOCK1_CORRIDOR_HALF_WIDTH
    reached_goal_x = x >= block_xy[0] - BLOCK1_HALF_SIZE + goal_offset
    not_way_past = x <= block_xy[0] + BLOCK1_HALF_SIZE + 0.45
    not_collapsed = z >= min_body_z
    return within_y and reached_goal_x and not_way_past and not_collapsed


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
    not_collapsed = z >= 0.25
    return within_y and back_left_of_plane5 and not_collapsed


def is_at_ground_turn_point(data, cfg):
    x, _, z = data.qpos[:3]
    return x <= cfg.ground_turn_x and z <= cfg.ground_turn_max_body_z


def print_status(data, prefix=""):
    pos = data.qpos[:3]
    roll, pitch, yaw = np.degrees(quat_to_rpy(data.qpos[3:7]))
    print(
        f"{prefix}t={data.time:.2f}s, pos=({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}), "
        f"rpy=({roll:.1f}, {pitch:.1f}, {yaw:.1f}) deg"
    )


def print_block_local_status(model, data, body_name, half_size, prefix=""):
    block_pos, block_vel = get_free_body_state(model, data, body_name)
    if block_pos is None:
        print(f"{prefix}{body_name}: freejoint state unavailable")
        return
    local_xy = data.qpos[:2] - block_pos[:2]
    margins = np.asarray([half_size, half_size], dtype=float) - np.abs(local_xy)
    print(
        f"{prefix}{body_name}: center=({block_pos[0]:.2f}, {block_pos[1]:.2f}, "
        f"{block_pos[2]:.3f}), robot_local=({local_xy[0]:.2f}, {local_xy[1]:.2f}), "
        f"base_margins=({margins[0]:.2f}, {margins[1]:.2f}), "
        f"robot_contact={free_body_touches_robot(model, data, body_name)}, "
        f"block_speed={float(np.linalg.norm(block_vel[:3])):.2f}"
    )


def print_block_motion_audit(model, data, body_name, reference_pos, prefix=""):
    """Print block translation and tilt relative to its commanded placement pose."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0 or model.body_jntnum[body_id] == 0:
        print(f"{prefix}{body_name}: freejoint pose unavailable")
        return
    joint_id = model.body_jntadr[body_id]
    qadr = model.jnt_qposadr[joint_id]
    vadr = model.jnt_dofadr[joint_id]
    pos = data.qpos[qadr:qadr + 3].copy()
    quat = data.qpos[qadr + 3:qadr + 7].copy()
    vel = data.qvel[vadr:vadr + 6].copy()
    roll, pitch, yaw = quat_to_rpy(quat)
    tilt = np.arccos(np.clip(np.cos(roll) * np.cos(pitch), -1.0, 1.0))
    reference_pos = np.asarray(reference_pos, dtype=float)
    shift_xy = float(np.linalg.norm(pos[:2] - reference_pos[:2]))
    print(
        f"{prefix}{body_name}: pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}), "
        f"shift_xy={shift_xy:.3f}m, dz={pos[2] - reference_pos[2]:+.3f}m, "
        f"tilt={np.degrees(tilt):.1f}deg, yaw={np.degrees(yaw):.1f}deg, "
        f"linear_speed={float(np.linalg.norm(vel[:3])):.3f}m/s, "
        f"angular_speed={float(np.linalg.norm(vel[3:])):.3f}rad/s"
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
        default="robotlab",
        help="Runtime tuning profile for policy-specific gait/approach behavior.",
    )
    parser.add_argument(
        "--policy",
        default="go2_moe_cts_v3.3_185k_0.6828_robotlab.pt",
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
    if resolved_profile != "robotlab":
        raise ValueError(
            "The H=5 sequence currently requires --sequence-profile robotlab; "
            "the default profile does not contain placements 4 and 5."
        )
    arena_xml = os.path.join(
        GO2_RL_GYM_ROOT,
        "resources",
        "robots",
        "go2",
        ARENA_XML_NAME,
    )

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
    if not np.isclose(model.opt.timestep, SIM_DT):
        raise ValueError(
            f"Model timestep {model.opt.timestep} does not match sequence SIM_DT {SIM_DT}."
        )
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
    source_poses = {
        "block1": BLOCK1_SOURCE_POS,
        "block2": BLOCK2_SOURCE_POS,
        "block3": BLOCK3_SOURCE_POS,
    }
    for body_name, source_pos in source_poses.items():
        if not set_free_body_pose(model, data, body_name, source_pos):
            raise ValueError(f"Could not initialize {body_name} at its visible source pose")
    mujoco.mj_forward(model, data)

    print("\nSequence target:")
    print(
        f"  H={HORIZON_PLACEMENTS}: five carried-block-to-task placements "
        "with capacity-one carry"
    )
    print(
        f"  graph unit: {GRAPH_UNIT_HEIGHT:.2f}m; movable footprint: "
        f"{2.0 * MOVABLE_BLOCK_HALF_SIZE:.2f}m x {2.0 * MOVABLE_BLOCK_HALF_SIZE:.2f}m"
    )
    print(
        f"  visible source poses: "
        + ", ".join(
            f"{name}=({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.3f})"
            for name, pos in source_poses.items()
        )
    )
    print(
        f"  block2 teleport center: "
        f"({BLOCK2_TELEPORT_CENTER[0]:.2f}, {BLOCK2_TELEPORT_CENTER[1]:.2f}, {BLOCK2_CENTER_Z:.3f})"
    )
    print(f"  block2 footprint: {2.0 * BLOCK2_HALF_SIZE:.2f}m x {2.0 * BLOCK2_HALF_SIZE:.2f}m")
    print(f"  block2 top z: {BLOCK2_TOP_Z:.2f}m")
    print("  block colors: block1=orange, block2=blue, block3=magenta")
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
        f"  appearance extra z: {cfg.teleport_visual_drop_extra_z:.2f}m "
        f"(initial block2 center z={cfg.teleport_drop_z + cfg.initial_block2_visual_drop_extra_z:.3f}m)"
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
        f"  block1 appearance z: {cfg.block1_drop_z + cfg.block1_plane1_visual_drop_extra_z:.3f}m "
        f"(base={cfg.block1_drop_z:.2f}m)"
    )
    print(f"  block1 climb trigger offset from front edge: {cfg.block1_goal_offset:.2f}m")
    print(
        f"  block1 intended face yaw: {cfg.block1_face_yaw_deg:.1f} deg, "
        f"turn stop yaw: {cfg.block1_turn_stop_yaw_deg:.1f} deg"
    )
    print(
        "  first orange bridge: carry blue around to west ground run-up "
        f"({BLOCK1_FIRST_BRIDGE_WEST_RUNUP_XY[0]:.2f}, "
        f"{BLOCK1_FIRST_BRIDGE_WEST_RUNUP_XY[1]:.2f}), align yaw=0 deg on ground, "
        f"then cross straight at {cfg.after_block1_climb_speed:.2f}m/s"
    )
    print(
        f"  plane2 trigger x >= "
        f"{PLANE2_CENTER[0] - PLANE2_HALF_SIZE[0] + cfg.plane2_goal_offset:.2f}"
    )
    print(
        f"  plane2 climb speed: {cfg.after_block1_climb_speed:.2f}, "
        f"Phase 9 straight climb speed: {PHASE9_STRAIGHT_SPEED:.2f}"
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
        f"{cfg.plane5_entry_y:.2f}), speed={PHASE9_STRAIGHT_SPEED:.2f}, "
        f"post_reach={cfg.plane5_post_reach_time:.2f}s"
    )
    print("  reviewer lifecycle: approach or safely clear each source/destination; 1s pickup/place")
    print("  capacity-one carry invariant: at most one block may be hidden/offstage")
    print("  block3 uses visible ground and north-storage staging")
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
            f"  ground block1 reviewer route: placement staging="
            f"({BLOCK1_SECOND_PLACE_WEST_X:.2f}, {BLOCK1_SECOND_PLACE_WEST_Y:.2f}), "
            f"final run-up=({BLOCK1_FINAL_RUNUP_X:.2f}, {BLOCK1_FINAL_RUNUP_Y:.2f}), "
            f"then cross straight at "
            f"{cfg.ground_forward_speed:.2f} m/s"
        )
        print(
            f"  ground block1 to plane1 climb: "
            f"speed={cfg.ground_forward_speed:.2f}, "
            f"timeout={cfg.ground_after_block1_climb_time:.2f}s, "
            f"target_x={PLANE1_CENTER[0] - PLANE1_HALF_SIZE[0] + cfg.ground_after_block1_plane1_goal_offset + cfg.ground_after_block1_plane1_extra_offset:.2f}, "
            f"target_offset={cfg.ground_after_block1_plane1_goal_offset + cfg.ground_after_block1_plane1_extra_offset:.2f} "
            f"(extra={cfg.ground_after_block1_plane1_extra_offset:.2f})"
        )
        if cfg.ground_turn_teleport_block3:
            print(
                f"  block3 final bridge pose, placed after the robot turns toward the gap: "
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
            f"XY-hold at platform center, wz={cfg.plane3_turn_speed:.2f}, "
            f"tol={cfg.plane3_turn_tolerance:.1f} deg"
        )
        print(
            f"  plane4 climb: speed={cfg.plane4_climb_speed:.2f}, "
            f"timeout={cfg.plane4_climb_timeout:.2f}s, "
            f"trigger y>={PLANE4_FRONT_EDGE_Y + cfg.plane4_goal_offset:.2f}, "
            f"z>={ON_PLANE4_MIN_BODY_Z:.2f}, "
            f"center_x={cfg.plane4_centerline_x:.2f}, "
            f"dynamic x/yaw centerline (nominal yaw={cfg.plane4_yaw_deg:.1f} deg), "
            f"final_drive={cfg.plane4_final_drive_time:.2f}s @ {cfg.plane4_final_drive_speed:.2f}"
        )
    print_status(data, prefix="  start ")

    if runtime_args.no_viewer:
        success = run_sequence(controller, model, data, None, cfg)
        if not success:
            raise SystemExit(1)
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = 1
            viewer.cam.distance = 5.0
            # Give a reviewer time to see all three source blocks before any
            # transport event starts. Physics remains paused during preview.
            time_module.sleep(SOURCE_PREVIEW_SECONDS)
            success = run_sequence(controller, model, data, viewer, cfg)
            print(
                "\nViewer left open with physics paused at the "
                f"{'successful final' if success else 'failure'} state."
            )
            while viewer.is_running():
                viewer.sync()
                time_module.sleep(0.02)
        if not success:
            raise SystemExit(1)


def run_sequence(controller, model, data, viewer, cfg):
    run_state = SequenceRunState()
    print_carry_state(run_state)
    print("\n" + "=" * 60)
    print("PHASE 0A: approach the visible blue block2 source")
    print("=" * 60)
    reached_block2_source = run_until(
        controller,
        model,
        data,
        viewer,
        command=[cfg.approach_speed, 0.0, 0.0],
        timeout_s=3.0,
        done_fn=lambda d: is_at_xy_zone(
            d,
            BLOCK2_SOURCE_APPROACH_XY,
            x_tolerance=0.10,
            y_tolerance=0.06,
            min_body_z=0.25,
        ),
        label="walk to the blue block2 source",
    )
    if not reached_block2_source:
        print("  Did not reach the blue block2 source pickup point.")
        return False
    if not reviewer_transport_event(
        viewer,
        "pick up blue block2",
        lambda: park_free_body(model, data, viewer, "block2", run_state),
    ):
        print("  Could not pick up source block2; stopping.")
        return False
    print("  block2 is being carried toward its first task pose.")

    print("\n" + "=" * 60)
    print("PHASE 1: carry block2 to its first placement point")
    print("=" * 60)
    approach_xy = BLOCK2_FIRST_PLACE_APPROACH_XY.copy()
    face_yaw = normalize_angle(np.radians(cfg.face_yaw_deg))
    transport_yaw = normalize_angle(np.radians(BLOCK2_FIRST_PLACE_APPROACH_YAW_DEG))
    if cfg.centerline_approach:
        print(
            f"  transport waypoint=({approach_xy[0]:.2f}, {approach_xy[1]:.2f}), "
            f"transport_yaw={BLOCK2_FIRST_PLACE_APPROACH_YAW_DEG:.1f} deg"
        )
        # The legacy centerline helper intentionally never commands reverse
        # motion and its gate is one-sided.  That is right for an obstacle
        # already in place, but it overshoots a reviewer placement waypoint.
        approach_command = xy_yaw_target_command(
            approach_xy,
            cfg.approach_speed,
            transport_yaw,
            cfg.centerline_yaw_kp,
            cfg.centerline_wz_limit,
            min_speed=0.05,
        )
        approach_label = (
            f"convergent transport approach to ({approach_xy[0]:.2f}, {approach_xy[1]:.2f})"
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
            return False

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
        done_fn=lambda d: is_at_xy_yaw_zone(
            d,
            approach_xy,
            transport_yaw,
            0.02,
            0.02,
            # Position first; a dedicated ground turn below handles heading
            # without letting the position controller idle for seconds.
            180.0,
            0.25,
        ),
        label=approach_label,
    )
    if not at_approach:
        print("  Did not reach block2 approach point; stopping before alignment.")
        return False

    print("\n" + "=" * 60)
    print("PHASE 1B: align with bridge 1 on the ground before placing block2")
    print("=" * 60)
    transport_yaw_err = normalize_angle(
        face_yaw - get_yaw_from_quat(data.qpos[3:7])
    )
    transport_turn_direction = float(np.sign(transport_yaw_err))
    if transport_turn_direction == 0.0:
        transport_turn_direction = 1.0
    aligned_for_first_bridge, _ = turn_with_xy_hold(
        controller,
        model,
        data,
        viewer,
        target_yaw=face_yaw,
        target_xy=approach_xy,
        turn_speed=cfg.plane1_return_align_speed,
        timeout_s=cfg.plane1_return_align_timeout,
        tolerance_deg=cfg.turn_tolerance,
        preferred_turn_direction=transport_turn_direction,
        xy_speed_limit=0.10,
    )
    if not aligned_for_first_bridge:
        print("  Did not align with bridge 1 before placing block2.")
        return False

    block2_initial_drop_z = cfg.teleport_drop_z + cfg.initial_block2_visual_drop_extra_z
    if not reviewer_transport_event(
        viewer,
        "place blue block2 at bridge 1/5",
        lambda: place_free_body(
            model,
            data,
            viewer,
            "block2",
            block2_pose(BLOCK2_TELEPORT_CENTER, center_z=block2_initial_drop_z),
            cfg,
            run_state,
            placement_index=1,
        ),
    ):
        print("  Could not place carried block2; stopping.")
        return False
    if not wait_for_block_drop(controller, model, data, viewer, cfg):
        return False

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
        return False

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
        done_fn=lambda d: is_on_or_past_block2(model, d),
        label="straight climb",
    )
    if not on_block:
        print_block_motion_audit(
            model,
            data,
            "block2",
            np.array(
                [
                    BLOCK2_TELEPORT_CENTER[0],
                    BLOCK2_TELEPORT_CENTER[1],
                    BLOCK2_CENTER_Z,
                ],
                dtype=float,
            ),
            prefix="  phase3 failure block motion: ",
        )
        print("  Did not reach teleported block2; stopping before plane1.")
        return False
    print_block_motion_audit(
        model,
        data,
        "block2",
        block2_pose(BLOCK2_TELEPORT_CENTER),
        prefix="  phase3 block motion: ",
    )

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
        return False
    print_block_motion_audit(
        model,
        data,
        "block2",
        block2_pose(BLOCK2_TELEPORT_CENTER),
        prefix="  phase4 block motion: ",
    )

    print("\n" + "=" * 60)
    print("PHASE 4B: clear bridge 1; leave blue block2 visible for later pickup")
    print("=" * 60)
    if not wait_until_robot_detached(
        controller,
        model,
        data,
        viewer,
        "block2",
        [cfg.plane1_speed, cfg.plane1_vy, 0.0],
        cfg,
    ):
        print("  Could not safely clear block2; stopping.")
        return False
    print("  blue block2 remains visible at bridge 1; orange block1 is picked up next.")

    print("\n" + "=" * 60)
    print("PHASE 5: pick up visible-source block1, then place it at task pose 2/5")
    print("=" * 60)
    block1_yaw = normalize_angle(np.radians(cfg.block1_face_yaw_deg))
    block1_turn_stop_yaw = normalize_angle(np.radians(cfg.block1_turn_stop_yaw_deg))

    if not reviewer_transport_event(
        viewer,
        "pick up orange block1 from plane1",
        lambda: park_free_body(model, data, viewer, "block1", run_state),
    ):
        print("  Could not pick up source block1; stopping.")
        return False
    print("  block1 is being carried toward its first task pose.")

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
    block1_task1_pos = block1_pose(center_z=block1_plane1_drop_z)
    print("  carrying orange block1; its first bridge remains empty until the robot arrives.")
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
        return False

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
                BLOCK1_TELEPORT_CENTER[0],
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
            return False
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
                tolerance_deg=cfg.plane1_return_align_tolerance,
                timeout_s=cfg.plane1_return_align_timeout,
                preferred_turn_direction=align_turn_direction,
            )
            if not aligned_to_block1:
                print("  Did not align yaw -90 on the returned lane before block1 approach.")
                return False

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
    print("PHASE 5D: carry orange block1 down to its first bridge location")
    print("=" * 60)
    reached_block1_place_staging = run_until(
        controller,
        model,
        data,
        viewer,
        command=[cfg.block1_speed, 0.0, 0.0],
        timeout_s=4.5,
        done_fn=lambda d: (
            d.qpos[1] <= BLOCK1_FIRST_PLACE_APPROACH_Y and d.qpos[2] <= 0.42
        ),
        label="carry orange block1 to bridge-2 placement staging",
    )
    if not reached_block1_place_staging:
        print("  Did not reach the first orange-block placement staging point.")
        return False
    if not reviewer_transport_event(
        viewer,
        "place orange block1 at bridge 2/5",
        lambda: place_free_body(
            model,
            data,
            viewer,
            "block1",
            block1_task1_pos,
            cfg,
            run_state,
            placement_index=2,
        ),
    ):
        print("  Could not place orange block1 at its first bridge.")
        return False

    print("\n" + "=" * 60)
    print("PHASE 5E: move beside the visible blue bridge, then pick blue block2 up")
    print("=" * 60)
    # Continue the exact Phase-6 command and split it at the first detached
    # physics state. This adds no dwell/hold steps and preserves gait timing.
    reached_blue_reuse_pickup = run_until(
        controller,
        model,
        data,
        viewer,
        command=[cfg.block1_speed, 0.0, 0.0],
        timeout_s=0.60,
        done_fn=lambda d: (
            d.qpos[1] <= BLOCK2_REUSE_PICKUP_Y + 0.10
            and not free_body_touches_robot(model, d, "block2")
        ),
        label="continue south until blue block2 is clear for pickup",
    )
    if not reached_blue_reuse_pickup:
        print("  Could not reach a detached blue-block pickup state.")
        return False
    if not reviewer_transport_event(
        viewer,
        "pick blue block2 up beside its first bridge",
        lambda: park_free_body(model, data, viewer, "block2", run_state),
    ):
        print("  Could not pick blue block2 up for bridge 3/5.")
        return False

    print("\n" + "=" * 60)
    print("PHASE 6: carry blue block2 around the visible orange bridge")
    print("=" * 60)
    east_yaw = normalize_angle(0.0)
    west_runup_approach_yaw = yaw_towards_xy(
        data,
        BLOCK1_FIRST_BRIDGE_WEST_RUNUP_XY,
    )
    bridge2_west_command = xy_yaw_target_command(
        BLOCK1_FIRST_BRIDGE_WEST_RUNUP_XY,
        cfg.block1_speed,
        west_runup_approach_yaw,
        yaw_kp=0.8,
        wz_limit=0.60,
        min_speed=0.05,
    )
    reached_bridge2_west_runup = run_until(
        controller,
        model,
        data,
        viewer,
        command=bridge2_west_command,
        timeout_s=6.0,
        done_fn=lambda d: (
            is_at_xy_yaw_zone(
                d,
                BLOCK1_FIRST_BRIDGE_WEST_RUNUP_XY,
                west_runup_approach_yaw,
                0.10,
                0.10,
                180.0,
                0.25,
            )
            and d.qpos[2] <= 0.42
        ),
        label="carry blue block2 around orange block1 to the west run-up",
    )
    if not reached_bridge2_west_runup:
        print("  Did not reach the west run-up beside orange block1.")
        return False

    print("\n" + "=" * 60)
    print("PHASE 7: align on the ground; do not turn on the 0.4 m block")
    print("=" * 60)
    aligned_for_bridge2, last_ground_turn_cmd = turn_with_xy_hold(
        controller,
        model,
        data,
        viewer,
        target_yaw=east_yaw,
        target_xy=BLOCK1_FIRST_BRIDGE_WEST_RUNUP_XY,
        turn_speed=cfg.after_block1_turn_speed,
        timeout_s=cfg.turn_timeout,
        tolerance_deg=cfg.after_block1_turn_tolerance,
        preferred_turn_direction=cfg.after_block1_turn_direction,
    )
    if not aligned_for_bridge2:
        print("  Did not finish the east-facing ground turn before bridge 2.")
        return False
    east_bridge_centerline_command = x_centerline_yaw_command(
        target_y=cfg.plane5_entry_y,
        speed=cfg.after_block1_climb_speed,
        target_yaw=east_yaw,
        lateral_kp=0.35,
        lateral_limit=0.08,
        yaw_kp=0.35,
        wz_limit=0.20,
    )
    exit_turn_transition(
        controller,
        model,
        data,
        viewer,
        start_cmd=(
            [cfg.after_block1_turn_vx, 0.0, 0.0]
            if cfg.after_block1_exit_zero_wz
            else last_ground_turn_cmd
        ),
        end_cmd=east_bridge_centerline_command(data),
        duration_s=cfg.align_exit_transition,
        final_target_yaw=east_yaw,
    )

    print("\n" + "=" * 60)
    print("PHASE 8: cross orange block1 continuously onto plane2")
    print("=" * 60)
    reached_plane2_place_staging = run_until(
        controller,
        model,
        data,
        viewer,
        command=east_bridge_centerline_command,
        timeout_s=cfg.after_block1_climb_time,
        done_fn=lambda d: is_on_plane2(d, cfg.plane2_goal_offset),
        label="continuous eastbound ground-to-block1-to-plane2 crossing",
    )
    if not reached_plane2_place_staging:
        print("  Did not cross orange block1 onto plane2 before timeout.")
        return False
    print_block_motion_audit(
        model,
        data,
        "block1",
        block1_task1_pos,
        prefix="  phase8 block motion: ",
    )

    print("\n" + "=" * 60)
    print("PHASE 8A: clear orange block1 without changing the gait command")
    print("=" * 60)
    if not wait_until_robot_detached(
        controller,
        model,
        data,
        viewer,
        "block1",
        east_bridge_centerline_command,
        cfg,
    ):
        print("  Could not safely clear block1; stopping.")
        return False
    print("  orange block1 remains visible at bridge 2.")

    print("\n" + "=" * 60)
    print("PHASE 8B: place blue block2 nearby on plane2 at bridge 3/5")
    print("=" * 60)
    block2_plane2_drop_pos = elevated_pose(
        BLOCK2_PLANE2_TELEPORT_POS,
        cfg.block2_plane2_visual_drop_extra_z,
    )
    if not reviewer_transport_event(
        viewer,
        "place blue block2 on plane2 at bridge 3/5",
        lambda: place_free_body(
            model,
            data,
            viewer,
            "block2",
            block2_plane2_drop_pos,
            cfg,
            run_state,
            placement_index=3,
        ),
    ):
        print("  Could not place blue block2 onto plane2; stopping.")
        return False

    print("\n" + "=" * 60)
    print("PHASE 8C: keep the same eastbound gait after placing bridge 3/5")
    print("=" * 60)
    print_status(data, prefix="  continuing ")

    print("\n" + "=" * 60)
    print("PHASE 9: cross blue block2 with a continuous straight gait")
    print("=" * 60)
    phase9_straight_command = lambda _data: np.array(
        [PHASE9_STRAIGHT_SPEED, 0.00, 0.00], dtype=np.float32
    )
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
        command=phase9_straight_command,
        timeout_s=cfg.plane2_continue_time,
        done_fn=lambda d: is_on_plane5(d, cfg.plane5_goal_offset),
        label=(
            f"continuous straight climb to plane5 lane "
            f"({plane5_approach_xy[0]:.2f}, {plane5_approach_xy[1]:.2f})"
        ),
    )
    if not on_plane5:
        print("  Did not reach plane5 before timeout.")
        return False
    print_block_motion_audit(
        model,
        data,
        "block2",
        BLOCK2_PLANE2_TELEPORT_POS,
        prefix="  phase9 block motion: ",
    )
    if cfg.plane5_post_reach_time > 0.0:
        drive_dynamic_for_duration(
            controller,
            model,
            data,
            viewer,
            command_fn=phase9_straight_command,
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
    print("PHASE 9B: move beside magenta block3, then pick it up")
    print("=" * 60)
    reached_block3_source = run_until(
        controller,
        model,
        data,
        viewer,
        command=xy_target_command(BLOCK3_SOURCE_APPROACH_XY, 0.45),
        timeout_s=2.0,
        done_fn=lambda d: is_at_xy_zone(
            d,
            BLOCK3_SOURCE_APPROACH_XY,
            x_tolerance=0.06,
            y_tolerance=0.06,
            min_body_z=ON_PLANE5_MIN_BODY_Z,
        ),
        label="approach magenta block3 source on plane5",
    )
    if not reached_block3_source:
        print("  Did not reach the magenta block3 pickup point.")
        return False
    if not reviewer_transport_event(
        viewer,
        "pick up magenta double-height block3",
        lambda: park_free_body(model, data, viewer, "block3", run_state),
    ):
        print("  Could not safely pick up source block3; stopping.")
        return False
    print("  block3 is now being carried.")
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
        return False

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
        return False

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
            return False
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
                    return False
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
        print("PHASE 12B: temporarily set magenta block3 down on the ground")
        print("=" * 60)
        if not reviewer_transport_event(
            viewer,
            "temporarily set magenta block3 down on the ground",
            lambda: set_down_free_body(
                model,
                data,
                viewer,
                "block3",
                BLOCK3_GROUND_TELEPORT_POS,
                cfg,
                run_state,
                "temporary ground staging",
            ),
        ):
            print("  Could not show block3's temporary ground placement.")
            return False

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
            return False

        if not reviewer_transport_event(
            viewer,
            "pick magenta block3 back up after temporary staging",
            lambda: park_free_body(model, data, viewer, "block3", run_state),
        ):
            print("  Could not pick block3 back up from temporary staging.")
            return False

        print("\n" + "=" * 60)
        print("PHASE 14A: carry magenta block3 north to a visible storage point")
        print("=" * 60)
        ground_block1_xy = np.array(
            [cfg.ground_block1_center_x, cfg.ground_block1_center_y],
            dtype=float,
        )
        ground_block1_drop_pos = block1_pose(
            ground_block1_xy,
            center_z=BLOCK1_HALF_HEIGHT + cfg.teleport_visual_drop_extra_z,
        )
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

        ground_block1_approach_command = y_centerline_yaw_command(
            BLOCK1_SECOND_PLACE_WEST_X,
            cfg.ground_forward_speed,
            ground_turn_yaw,
            lateral_kp=1.0,
            lateral_limit=0.45,
            yaw_kp=0.8,
            wz_limit=0.45,
        )
        block3_storage_approach_command = y_centerline_yaw_command(
            BLOCK3_NORTH_STORAGE_APPROACH_X,
            cfg.ground_forward_speed,
            ground_turn_yaw,
            lateral_kp=1.0,
            lateral_limit=0.25,
            yaw_kp=0.8,
            wz_limit=0.45,
        )
        reached_block3_storage_staging = run_until(
            controller,
            model,
            data,
            viewer,
            command=block3_storage_approach_command,
            timeout_s=5.0,
            done_fn=lambda d: (
                d.qpos[1] >= BLOCK3_NORTH_STORAGE_APPROACH_Y - 0.05
                and d.qpos[1] <= BLOCK3_NORTH_STORAGE_APPROACH_Y + 0.08
                and abs(d.qpos[0] - BLOCK3_NORTH_STORAGE_APPROACH_X) <= 0.12
                and d.qpos[2] <= 0.42
            ),
            label="carry magenta block3 north to the visible-storage staging",
        )
        if not reached_block3_storage_staging:
            print("  Did not reach the north storage staging point with block3.")
            return False

        if not reviewer_transport_event(
            viewer,
            "set magenta block3 down at the visible north storage point",
            lambda: set_down_free_body(
                model,
                data,
                viewer,
                "block3",
                BLOCK3_NORTH_STORAGE_POS,
                cfg,
                run_state,
                "north relay storage",
            ),
        ):
            print("  Could not set block3 down at visible north storage.")
            return False

        print("\n" + "=" * 60)
        print("PHASE 14B: return empty-handed to the visible orange block1")
        print("=" * 60)
        south_yaw = normalize_angle(-0.5 * np.pi)
        aligned_south, last_turn_cmd = turn_with_gait(
            controller,
            model,
            data,
            viewer,
            target_yaw=south_yaw,
            turn_vx=cfg.ground_turn_vx,
            turn_speed=cfg.ground_turn_speed,
            tolerance_deg=cfg.ground_turn_tolerance,
            timeout_s=cfg.ground_turn_timeout,
            preferred_turn_direction=-1.0,
        )
        if not aligned_south:
            print("  Did not align south before returning for orange block1.")
            return False
        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=last_turn_cmd,
            end_cmd=[cfg.ground_forward_speed, 0.0, 0.0],
            duration_s=cfg.align_exit_transition,
            final_target_yaw=south_yaw,
        )
        reached_block1_reuse_pickup = run_until(
            controller,
            model,
            data,
            viewer,
            command=xy_yaw_target_command(
                BLOCK1_REUSE_PICKUP_XY,
                cfg.ground_forward_speed,
                south_yaw,
                yaw_kp=0.8,
                wz_limit=0.45,
                min_speed=0.05,
            ),
            timeout_s=6.5,
            done_fn=lambda d: is_at_xy_yaw_zone(
                d,
                BLOCK1_REUSE_PICKUP_XY,
                south_yaw,
                0.10,
                0.10,
                8.0,
                0.25,
            ),
            label="return empty-handed to orange block1 reuse pickup",
        )
        if not reached_block1_reuse_pickup:
            print("  Did not reach the orange block1 reuse pickup point.")
            return False
        if not reviewer_transport_event(
            viewer,
            "pick orange block1 up beside bridge 2",
            lambda: park_free_body(model, data, viewer, "block1", run_state),
        ):
            print("  Could not pick orange block1 up for bridge 4/5.")
            return False

        print("\n" + "=" * 60)
        print("PHASE 14C: carry orange block1 north to its second bridge")
        print("=" * 60)
        aligned_north, last_turn_cmd = turn_with_gait(
            controller,
            model,
            data,
            viewer,
            target_yaw=ground_turn_yaw,
            turn_vx=cfg.ground_turn_vx,
            turn_speed=cfg.ground_turn_speed,
            tolerance_deg=cfg.ground_turn_tolerance,
            timeout_s=cfg.ground_turn_timeout,
            preferred_turn_direction=-1.0,
        )
        if not aligned_north:
            print("  Did not align north after picking orange block1 up.")
            return False
        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=last_turn_cmd,
            end_cmd=[cfg.ground_forward_speed, 0.0, 0.0],
            duration_s=cfg.align_exit_transition,
            final_target_yaw=ground_turn_yaw,
        )
        reached_ground_block1_staging = run_until(
            controller,
            model,
            data,
            viewer,
            command=ground_block1_approach_command,
            timeout_s=5.0,
            done_fn=lambda d: (
                d.qpos[1] >= BLOCK1_SECOND_PLACE_WEST_Y - 0.05
                and d.qpos[1] <= BLOCK1_SECOND_PLACE_WEST_Y + 0.10
                and abs(d.qpos[0] - BLOCK1_SECOND_PLACE_WEST_X) <= 0.12
                and d.qpos[2] <= 0.42
            ),
            label="carry orange block1 north to its west-side placement staging",
        )
        if not reached_ground_block1_staging:
            print("  Did not return north with orange block1.")
            return False

        print("\n" + "=" * 60)
        print("PHASE 14D: align east on the ground before placing orange block1")
        print("=" * 60)
        east_yaw = normalize_angle(0.0)
        # The 0.35 s blend from wz=-5 to zero adds about 11 deg of clockwise
        # rotation. Stop the turn early so the straight run-up begins at yaw 0.
        east_turn_stop_yaw = normalize_angle(np.radians(12.0))
        aligned_east_on_ground, place_east_turn_cmd = turn_with_gait(
            controller,
            model,
            data,
            viewer,
            target_yaw=east_turn_stop_yaw,
            turn_vx=cfg.ground_turn_vx,
            turn_speed=cfg.ground_turn_speed,
            tolerance_deg=cfg.ground_turn_tolerance,
            timeout_s=cfg.ground_turn_timeout,
            preferred_turn_direction=-1.0,
        )
        if not aligned_east_on_ground:
            print("  Did not align east at the west-side bridge staging point.")
            return False

        orange_place_approach_command = xy_yaw_target_command(
            BLOCK1_SECOND_PLACE_APPROACH_XY,
            cfg.plane1_return_speed,
            east_yaw,
            yaw_kp=0.8,
            wz_limit=0.45,
            min_speed=0.05,
        )
        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=place_east_turn_cmd,
            end_cmd=orange_place_approach_command(data),
            duration_s=cfg.align_exit_transition,
            final_target_yaw=east_yaw,
        )
        reached_orange_place_staging = run_until(
            controller,
            model,
            data,
            viewer,
            command=orange_place_approach_command,
            timeout_s=2.5,
            done_fn=lambda d: is_at_xy_yaw_zone(
                d,
                BLOCK1_SECOND_PLACE_APPROACH_XY,
                east_yaw,
                0.08,
                0.10,
                8.0,
                0.25,
            ),
            label="walk beside the orange bridge-4 placement pose",
        )
        if not reached_orange_place_staging:
            print("  Did not reach the orange bridge-4 placement staging point.")
            return False
        if not reviewer_transport_event(
            viewer,
            "place orange block1 at bridge 4/5",
            lambda: place_free_body(
                model,
                data,
                viewer,
                "block1",
                ground_block1_drop_pos,
                cfg,
                run_state,
                placement_index=4,
            ),
        ):
            print("  Could not place block1 on the ground path.")
            return False

        print("\n" + "=" * 60)
        print("PHASE 14E: walk to north storage and pick up magenta block3")
        print("=" * 60)
        aligned_to_storage, storage_turn_cmd = turn_with_gait(
            controller,
            model,
            data,
            viewer,
            target_yaw=ground_turn_yaw,
            turn_vx=cfg.ground_turn_vx,
            turn_speed=cfg.ground_turn_speed,
            tolerance_deg=cfg.ground_turn_tolerance,
            timeout_s=cfg.ground_turn_timeout,
            preferred_turn_direction=1.0,
        )
        if not aligned_to_storage:
            print("  Did not align north toward block3 storage.")
            return False
        storage_pickup_xy = np.array(
            [BLOCK3_NORTH_STORAGE_APPROACH_X, BLOCK3_NORTH_STORAGE_APPROACH_Y],
            dtype=float,
        )
        storage_pickup_command = xy_yaw_target_command(
            storage_pickup_xy,
            cfg.plane1_return_speed,
            ground_turn_yaw,
            yaw_kp=0.8,
            wz_limit=0.45,
            min_speed=0.05,
        )
        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=storage_turn_cmd,
            end_cmd=storage_pickup_command(data),
            duration_s=cfg.align_exit_transition,
            final_target_yaw=ground_turn_yaw,
        )
        reached_storage_pickup = run_until(
            controller,
            model,
            data,
            viewer,
            command=storage_pickup_command,
            timeout_s=cfg.ground_forward_time,
            done_fn=lambda d: (
                is_at_xy_yaw_zone(
                    d,
                    storage_pickup_xy,
                    ground_turn_yaw,
                    0.10,
                    0.08,
                    15.0,
                    0.25,
                )
                and d.qpos[2] <= 0.42
                and not free_body_touches_robot(model, d, "block3")
            ),
            label="approach visible block3 at north storage",
        )
        if not reached_storage_pickup:
            print("  Did not reach a detached north-storage pickup pose.")
            return False
        if not reviewer_transport_event(
            viewer,
            "pick magenta block3 up at north storage",
            lambda: park_free_body(model, data, viewer, "block3", run_state),
        ):
            print("  Could not pick block3 back up from visible north storage.")
            return False

        print("\n" + "=" * 60)
        print("PHASE 14F: return with magenta block3 to the west run-up")
        print("=" * 60)
        aligned_south_after_storage, storage_return_turn_cmd = turn_with_gait(
            controller,
            model,
            data,
            viewer,
            target_yaw=south_yaw,
            turn_vx=cfg.ground_turn_vx,
            turn_speed=cfg.ground_turn_speed,
            tolerance_deg=cfg.ground_turn_tolerance,
            timeout_s=cfg.ground_turn_timeout,
            preferred_turn_direction=-1.0,
        )
        if not aligned_south_after_storage:
            print("  Did not align south after picking block3 up.")
            return False
        west_runup_xy = np.array(
            [BLOCK1_FINAL_RUNUP_X, BLOCK1_FINAL_RUNUP_Y],
            dtype=float,
        )
        return_to_west_command = xy_yaw_target_command(
            west_runup_xy,
            cfg.plane1_return_speed,
            south_yaw,
            yaw_kp=0.8,
            wz_limit=0.45,
            min_speed=0.05,
        )
        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=storage_return_turn_cmd,
            end_cmd=return_to_west_command(data),
            duration_s=cfg.align_exit_transition,
            final_target_yaw=south_yaw,
        )
        returned_to_west_runup = run_until(
            controller,
            model,
            data,
            viewer,
            command=return_to_west_command,
            timeout_s=cfg.ground_forward_time,
            done_fn=lambda d: (
                is_at_xy_yaw_zone(
                    d,
                    west_runup_xy,
                    south_yaw,
                    0.10,
                    0.10,
                    15.0,
                    0.25,
                )
                and d.qpos[2] <= 0.42
            ),
            label="return south to the west run-up while carrying block3",
        )
        if not returned_to_west_runup:
            print("  Did not return to the west run-up with block3.")
            return False

        return_east_turn_stop_yaw = normalize_angle(np.radians(-12.0))
        realigned_east_after_storage, return_east_turn_cmd = turn_with_gait(
            controller,
            model,
            data,
            viewer,
            target_yaw=return_east_turn_stop_yaw,
            turn_vx=cfg.ground_turn_vx,
            turn_speed=cfg.ground_turn_speed,
            tolerance_deg=cfg.ground_turn_tolerance,
            timeout_s=cfg.ground_turn_timeout,
            preferred_turn_direction=1.0,
        )
        if not realigned_east_after_storage:
            print("  Did not realign east after the block3 storage round trip.")
            return False
        final_bridge_centerline_command = x_centerline_yaw_command(
            target_y=ground_block1_xy[1],
            speed=cfg.ground_forward_speed,
            target_yaw=east_yaw,
            lateral_kp=0.35,
            lateral_limit=0.08,
            yaw_kp=0.35,
            wz_limit=0.20,
        )
        print_status(data, prefix="  robot before ground bridge approach ")
        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=return_east_turn_cmd,
            end_cmd=final_bridge_centerline_command(data),
            duration_s=cfg.align_exit_transition,
            final_target_yaw=east_yaw,
        )

        print("\n" + "=" * 60)
        print("PHASE 15: walk straight east onto ground block1")
        print("=" * 60)
        on_ground_block1 = run_until(
            controller,
            model,
            data,
            viewer,
            command=final_bridge_centerline_command,
            timeout_s=cfg.ground_forward_time,
            done_fn=lambda d: is_on_or_past_ground_block1_from_west(
                d,
                ground_block1_xy,
                cfg.ground_block1_goal_offset,
                cfg.ground_block1_min_body_z,
            ),
            label="straight west-to-east walk onto ground block1",
        )
        if not on_ground_block1:
            print("  Did not climb onto ground block1 before timeout.")
            return False
        print_block_motion_audit(
            model,
            data,
            "block1",
            ground_block1_drop_pos,
            prefix="  phase15 block motion: ",
        )
        print_block_local_status(
            model,
            data,
            "block1",
            BLOCK1_HALF_SIZE,
            prefix="  phase15 support audit: ",
        )

        if cfg.ground_turn_teleport_block3:
            print("\n" + "=" * 60)
            print("PHASE 15B: keep carrying block3 toward its final destination")
            print("=" * 60)
            print("  magenta block3 stays carried until the robot reaches its final bridge.")

        print("\n" + "=" * 60)
        print("PHASE 16: keep the east heading; no turn on the movable block")
        print("=" * 60)
        print("  The robot keeps the same continuous eastbound centerline gait.")

        print("\n" + "=" * 60)
        print("PHASE 17: climb forward from ground block1 onto plane1")
        print("=" * 60)
        on_plane1_again = run_until(
            controller,
            model,
            data,
            viewer,
            command=final_bridge_centerline_command,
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
            return False

        print_block_motion_audit(
            model,
            data,
            "block1",
            ground_block1_drop_pos,
            prefix="  phase17 block motion: ",
        )

        print("  block1 remains at its final-use bridge pose for reviewer visibility.")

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
        plane3_lane_command = xy_yaw_target_command(
            plane3_lane_xy,
            cfg.plane1_to_plane3_lane_speed,
            plane3_lane_yaw,
            cfg.plane1_to_plane3_lane_yaw_kp,
            cfg.plane1_to_plane3_lane_wz_limit,
            min_speed=0.05,
        )
        reached_plane3_lane = run_until(
            controller,
            model,
            data,
            viewer,
            command=plane3_lane_command,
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
            return False

        print("\n" + "=" * 60)
        print("PHASE 18A: blend from lane control into the eastbound run-up")
        print("=" * 60)
        # Phase 18 has already brought both position and yaw into the lane
        # gate.  Reusing that coherent command avoids an unnecessary yaw-only
        # turn whose 0.35 s exit blend previously rotated the robot past 30 deg.
        exit_turn_transition(
            controller,
            model,
            data,
            viewer,
            start_cmd=plane3_lane_command(data),
            end_cmd=[cfg.plane3_climb_speed, 0.0, 0.0],
            duration_s=cfg.align_exit_transition,
            final_target_yaw=plane3_lane_yaw,
        )

        print("\n" + "=" * 60)
        print("PHASE 18B: continue the straight run-up while carrying block3")
        print("=" * 60)
        # Start Phase 19's exact straight command now.  Block3 stays in the
        # carry slot until the robot stands on plane3 and faces the final gap.
        reached_block3_final_staging = run_until(
            controller,
            model,
            data,
            viewer,
            command=[cfg.plane3_climb_speed, 0.0, 0.0],
            timeout_s=2.5,
            done_fn=lambda d: d.qpos[0] >= 2.00 and d.qpos[2] >= ON_PLANE1_MIN_BODY_Z,
            label="carry magenta block3 near the final bridge gap",
        )
        if not reached_block3_final_staging:
            print("  Did not reach the final plane3 run-up staging point.")
            return False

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
            return False

        print("\n" + "=" * 60)
        print("PHASE 20: left turn 90 deg on plane3")
        print("=" * 60)
        plane3_turn_yaw = normalize_angle(np.radians(cfg.plane3_turn_yaw_deg))
        turned_on_plane3, _ = turn_with_xy_hold(
            controller,
            model,
            data,
            viewer,
            target_yaw=plane3_turn_yaw,
            target_xy=np.array([3.05, 0.38], dtype=float),
            turn_speed=cfg.plane3_turn_speed,
            timeout_s=cfg.plane3_turn_timeout,
            tolerance_deg=cfg.plane3_turn_tolerance,
            preferred_turn_direction=cfg.plane3_turn_direction,
        )
        if not turned_on_plane3:
            print("  Did not finish the plane3 left turn before timeout.")
            return False

        base_roll, base_pitch, base_yaw = quat_to_rpy(data.qpos[3:7])
        final_place_yaw_error = abs(normalize_angle(plane3_turn_yaw - base_yaw))
        ready_for_final_placement = (
            abs(data.qpos[0] - PLANE3_CENTER[0]) <= 0.15
            and data.qpos[1] <= 0.50
            and data.qpos[2] >= ON_PLANE3_MIN_BODY_Z
            and abs(base_roll) <= np.radians(15.0)
            and abs(base_pitch) <= np.radians(15.0)
            and final_place_yaw_error <= np.radians(5.0)
        )
        if not ready_for_final_placement:
            print_status(data, prefix="  final placement staging not ready ")
            print("  Did not reach a safe pose for placing block3 in front of the robot.")
            return False

        print("\n" + "=" * 60)
        print("PHASE 20B: place magenta block3 in the final gap")
        print("=" * 60)
        block3_plane1_drop_pos = elevated_pose(
            BLOCK3_PLANE1_TELEPORT_POS,
            cfg.teleport_visual_drop_extra_z,
        )
        if not reviewer_transport_event(
            viewer,
            "place magenta block3 at final bridge 5/5",
            lambda: place_free_body(
                model,
                data,
                viewer,
                "block3",
                block3_plane1_drop_pos,
                cfg,
                run_state,
                placement_index=5,
            ),
        ):
            print("  Could not place block3 at the final bridge.")
            return False
        # Intentionally clear the turn command before the forward ramp.  This
        # zero-command restart is part of the tested successful final segment.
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
        # Keep the robot on the physical x=3.10 centerline of the 0.4 m-wide
        # bridge.  A fixed body-forward command cannot recover the small
        # phase-dependent lateral drift accumulated by the longer carry route.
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
                f"(nominal x={cfg.plane4_centerline_x:.2f}, yaw={cfg.plane4_yaw_deg:.1f})"
            ),
        )
        if not on_plane4:
            print_block_local_status(
                model,
                data,
                "block3",
                MOVABLE_BLOCK_HALF_SIZE,
                prefix="  phase21 support audit: ",
            )
            print("  Did not climb onto plane4 before timeout.")
            return False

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

        print("  block3 remains at its final-use bridge pose for reviewer visibility.")

    if run_state.placements != HORIZON_PLACEMENTS:
        print(
            f"  Placement count mismatch: completed {run_state.placements}, "
            f"required {HORIZON_PLACEMENTS}."
        )
        return False
    if run_state.carried_body is not None:
        print(
            f"  Carry-state mismatch: sequence ended while carrying "
            f"{run_state.carried_body}."
        )
        return False

    print("\n" + "=" * 60)
    print("SEQUENCE COMPLETE")
    print("=" * 60)
    print_status(data, prefix="  final ")
    print(f"  verified placements: {run_state.placements}/{HORIZON_PLACEMENTS}")
    print("  verified carry occupancy: 0/1 (capacity-one invariant satisfied)")
    return True


if __name__ == "__main__":
    main()
