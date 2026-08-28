"""H=5 one-placement/one-variable attribution for the 0.4 m sequence.

This runner imports the frozen reviewer sequence and changes only the five
counted task-placement poses.  Robot initialization, commands, waypoints,
policy, block masses, arena geometry, source/storage poses, and carry
choreography remain unchanged.

The placement distributions follow the H=1 constrained-placement convention:

* lateral offset: U(-A, A)
* nonpenetrating downstream gap: U(0, A)
* block yaw: U(-B, B), with the rotated half-extent used to recompute the
  longitudinal center so the block does not start inside the downstream plane

Placements 1--4 have one downstream seam and support the full convention.
Placement 5 is a zero-clearance two-sided fit, so it receives lateral noise
only; its longitudinal gap and yaw are always zero.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch

import sequence_h5_reviewer_single_carry_04m as nominal


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "diagnostics" / "h5_placement_attribution_04m_2026-08-24"
)
TRIAL_FIELDS = (
    "condition_id",
    "family",
    "active_placement",
    "active_variable",
    "lateral_amplitude_cm",
    "gap_amplitude_cm",
    "yaw_amplitude_deg",
    "trial_index",
    "trial_seed",
    "sequence_success",
    "failure_phase",
    "failure_reason",
    "placements_completed",
    "carry_final",
    "sim_time_s",
    "wall_time_s",
    "final_base_x",
    "final_base_y",
    "final_base_z",
    "final_roll_deg",
    "final_pitch_deg",
    "final_yaw_deg",
    "placement_events_executed",
    "perturbation_attempted",
    "perturbation_executed",
    "failure_timing",
    "log_path",
)
PLACEMENT_FIELDS = (
    "condition_id",
    "trial_index",
    "trial_seed",
    "placement_index",
    "body_name",
    "travel_axis",
    "noise_active",
    "active_variable",
    "nominal_x",
    "nominal_y",
    "nominal_z",
    "actual_x",
    "actual_y",
    "actual_z",
    "u_lateral",
    "u_gap",
    "u_yaw",
    "lateral_error_m",
    "gap_m",
    "yaw_error_deg",
    "forward_half_extent_m",
    "yaw_clearance_shift_m",
    "effective_max_seam_opening_m",
    "downstream_seam_m",
    "executed",
    "execution_status",
    "platform_min_contact_dist_m",
)
AUDIT_FIELDS = (
    "condition_id",
    "trial_index",
    "trial_seed",
    "placement_index",
    "body_name",
    "audit_label",
    "block_x",
    "block_y",
    "block_z",
    "shift_from_actual_xy_m",
    "tilt_deg",
    "yaw_deg",
    "linear_speed_m_s",
    "angular_speed_rad_s",
)


@dataclass(frozen=True)
class SweepCondition:
    identifier: str
    family: str
    lateral_amplitude_m: float
    gap_amplitude_m: float
    yaw_amplitude_deg: float
    trials: int
    active_placement: Optional[int] = None
    active_variable: str = "none"


@dataclass(frozen=True)
class PlacementSpec:
    index: int
    body_name: str
    travel_axis: int
    lateral_axis: int
    nominal_pos: Tuple[float, float, float]
    downstream_seam_m: float
    downstream_bodies: Tuple[str, ...]
    allow_gap: bool = True
    allow_yaw: bool = True

    @property
    def travel_axis_name(self) -> str:
        return "+X" if self.travel_axis == 0 else "+Y"


@dataclass
class PlacementDraw:
    condition_id: str
    placement_index: int
    body_name: str
    travel_axis: str
    noise_active: bool
    active_variable: str
    nominal_pos: np.ndarray
    actual_pos: np.ndarray
    u_lateral: float
    u_gap: float
    u_yaw: float
    lateral_error_m: float
    gap_m: float
    yaw_error_deg: float
    forward_half_extent_m: float
    yaw_clearance_shift_m: float
    effective_max_seam_opening_m: float
    downstream_seam_m: float
    executed: bool = False
    execution_status: str = "not_reached"
    platform_min_contact_dist_m: Optional[float] = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def rotated_square_half_extent(half_size_m: float, yaw_rad: float) -> float:
    """World X/Y half-extent of a square rotated about world Z."""
    return float(
        half_size_m * (abs(math.cos(yaw_rad)) + abs(math.sin(yaw_rad)))
    )


def build_placement_specs() -> Tuple[PlacementSpec, ...]:
    return (
        PlacementSpec(
            1,
            "block2",
            1,
            0,
            (
                float(nominal.BLOCK2_TELEPORT_CENTER[0]),
                float(nominal.BLOCK2_TELEPORT_CENTER[1]),
                float(nominal.BLOCK2_CENTER_Z),
            ),
            float(nominal.PLANE1_FRONT_EDGE_Y),
            ("plane1",),
        ),
        PlacementSpec(
            2,
            "block1",
            0,
            1,
            (
                float(nominal.BLOCK1_TELEPORT_CENTER[0]),
                float(nominal.BLOCK1_TELEPORT_CENTER[1]),
                float(nominal.BLOCK1_CENTER_Z),
            ),
            float(nominal.PLANE2_CENTER[0] - nominal.PLANE2_HALF_SIZE[0]),
            ("plane2",),
        ),
        PlacementSpec(
            3,
            "block2",
            0,
            1,
            tuple(float(value) for value in nominal.BLOCK2_PLANE2_TELEPORT_POS),
            float(nominal.PLANE5_LEFT_EDGE_X),
            ("plane5",),
        ),
        PlacementSpec(
            4,
            "block1",
            0,
            1,
            (
                float(nominal.BLOCK1_GROUND_TELEPORT_CENTER[0]),
                float(nominal.BLOCK1_GROUND_TELEPORT_CENTER[1]),
                float(nominal.BLOCK1_HALF_HEIGHT),
            ),
            float(nominal.PLANE1_CENTER[0] - nominal.PLANE1_HALF_SIZE[0]),
            ("plane1",),
        ),
        PlacementSpec(
            5,
            "block3",
            1,
            0,
            tuple(float(value) for value in nominal.BLOCK3_PLANE1_TELEPORT_POS),
            float(nominal.PLANE4_FRONT_EDGE_Y),
            ("plane3", "plane4"),
            allow_gap=False,
            allow_yaw=False,
        ),
    )


PLACEMENT_SPECS = build_placement_specs()
SPEC_BY_INDEX = {spec.index: spec for spec in PLACEMENT_SPECS}


def build_schedule(
    suite: str,
    trials_per_condition: int,
    nominal_trials: int,
) -> Tuple[SweepCondition, ...]:
    if trials_per_condition <= 0 or nominal_trials <= 0:
        raise ValueError("Trial counts must be positive.")
    nominal_condition = SweepCondition(
        "nominal",
        "nominal",
        0.0,
        0.0,
        0.0,
        nominal_trials,
        active_variable="none",
    )
    attribution_conditions = []
    for placement_index in range(1, nominal.HORIZON_PLACEMENTS + 1):
        attribution_conditions.append(
            SweepCondition(
                f"p{placement_index}_lateral_02cm",
                "attribution_lateral",
                0.02,
                0.0,
                0.0,
                trials_per_condition,
                active_placement=placement_index,
                active_variable="lateral",
            )
        )
        if placement_index < 5:
            attribution_conditions.append(
                SweepCondition(
                    f"p{placement_index}_gap_02cm",
                    "attribution_gap",
                    0.0,
                    0.02,
                    0.0,
                    trials_per_condition,
                    active_placement=placement_index,
                    active_variable="gap",
                )
            )
            attribution_conditions.append(
                SweepCondition(
                    f"p{placement_index}_yaw_05deg",
                    "attribution_yaw",
                    0.0,
                    0.0,
                    5.0,
                    trials_per_condition,
                    active_placement=placement_index,
                    active_variable="yaw",
                )
            )
    attribution_conditions = tuple(attribution_conditions)
    if suite == "nominal":
        return (nominal_condition,)
    if suite == "attribution_mild":
        return (nominal_condition,) + attribution_conditions
    if suite == "attribution_smoke":
        return (
            SweepCondition(
                "nominal",
                "nominal",
                0.0,
                0.0,
                0.0,
                1,
                active_variable="none",
            ),
        ) + tuple(
            SweepCondition(
                condition.identifier,
                condition.family,
                condition.lateral_amplitude_m,
                condition.gap_amplitude_m,
                condition.yaw_amplitude_deg,
                1,
                active_placement=condition.active_placement,
                active_variable=condition.active_variable,
            )
            for condition in attribution_conditions
        )
    raise ValueError(f"Unknown suite: {suite}")


def placement_standard_draws(base_seed: int, trial_index: int):
    """Return the five paired placement draws for one H=5 trial.

    H=1 creates one PCG64 generator from the trial seed and consumes its
    placement variables in a fixed order.  H=5 extends that convention by
    consuming lateral, gap, and yaw for placements 1 through 5 in order.
    Every amplitude cell therefore reuses exactly the same normalized draws.
    """
    trial_seed = int(base_seed) + int(trial_index)
    rng = np.random.Generator(np.random.PCG64(trial_seed))
    return {
        placement_index: (
            float(rng.uniform(-1.0, 1.0)),
            float(rng.uniform(0.0, 1.0)),
            float(rng.uniform(-1.0, 1.0)),
        )
        for placement_index in range(1, nominal.HORIZON_PLACEMENTS + 1)
    }


def sample_placement_plan(
    condition: SweepCondition,
    base_seed: int,
    trial_index: int,
) -> Dict[int, PlacementDraw]:
    draws: Dict[int, PlacementDraw] = {}
    standard_draws = placement_standard_draws(base_seed, trial_index)
    if condition.active_placement is not None and condition.active_variable not in (
        "lateral",
        "gap",
        "yaw",
    ):
        raise ValueError(
            f"Unsupported attribution variable: {condition.active_variable!r}."
        )
    for spec in PLACEMENT_SPECS:
        lateral_unit, gap_unit, yaw_unit = standard_draws[spec.index]
        placement_selected = (
            condition.active_placement is None
            or condition.active_placement == spec.index
        )
        if condition.active_placement is not None and placement_selected:
            # Attribution cells use the same normalized draw for a given
            # variable/trial across P1..P5, so placement sensitivity is paired.
            paired_lateral, paired_gap, paired_yaw = standard_draws[1]
            if condition.active_variable == "lateral":
                lateral_unit = paired_lateral
            elif condition.active_variable == "gap":
                gap_unit = paired_gap
            elif condition.active_variable == "yaw":
                yaw_unit = paired_yaw
        noise_active = condition.active_placement is not None and placement_selected and any(
            (
                condition.lateral_amplitude_m,
                condition.gap_amplitude_m,
                condition.yaw_amplitude_deg,
            )
        )
        lateral_amplitude = (
            condition.lateral_amplitude_m
            if placement_selected and condition.active_variable == "lateral"
            else 0.0
        )
        gap_amplitude = (
            condition.gap_amplitude_m
            if placement_selected and condition.active_variable == "gap"
            else 0.0
        )
        yaw_amplitude = (
            condition.yaw_amplitude_deg
            if placement_selected and condition.active_variable == "yaw"
            else 0.0
        )
        lateral = lateral_unit * lateral_amplitude
        gap = gap_unit * gap_amplitude if spec.allow_gap else 0.0
        yaw_deg = yaw_unit * yaw_amplitude if spec.allow_yaw else 0.0
        yaw_rad = math.radians(yaw_deg)
        forward_half_extent = rotated_square_half_extent(
            nominal.MOVABLE_BLOCK_HALF_SIZE,
            yaw_rad,
        )
        nominal_pos = np.asarray(spec.nominal_pos, dtype=float)
        actual_pos = nominal_pos.copy()
        actual_pos[spec.lateral_axis] += lateral
        if spec.allow_gap and (gap != 0.0 or yaw_deg != 0.0):
            actual_pos[spec.travel_axis] = (
                spec.downstream_seam_m - forward_half_extent - gap
            )
        else:
            # Placement 5 exactly fills a two-sided 0.4 m gap.  Any
            # longitudinal displacement or non-zero yaw would penetrate one
            # fixed platform, so only its lateral coordinate is perturbed.
            gap = 0.0
            yaw_deg = 0.0
            yaw_rad = 0.0
            forward_half_extent = nominal.MOVABLE_BLOCK_HALF_SIZE

        downstream_edge = actual_pos[spec.travel_axis] + forward_half_extent
        expected_edge = spec.downstream_seam_m - gap
        if not math.isclose(downstream_edge, expected_edge, abs_tol=1e-10):
            raise RuntimeError(
                f"Placement {spec.index} seam construction failed: "
                f"edge={downstream_edge}, expected={expected_edge}."
            )
        if spec.index == 5:
            upstream_seam = float(
                nominal.PLANE3_CENTER[1] + nominal.PLANE3_HALF_SIZE[1]
            )
            upstream_edge = actual_pos[1] - forward_half_extent
            if not math.isclose(upstream_edge, upstream_seam, abs_tol=1e-10):
                raise RuntimeError("Placement 5 no longer fits its upstream seam.")

        draws[spec.index] = PlacementDraw(
            condition_id=condition.identifier,
            placement_index=spec.index,
            body_name=spec.body_name,
            travel_axis=spec.travel_axis_name,
            noise_active=noise_active,
            active_variable=(condition.active_variable if noise_active else "none"),
            nominal_pos=nominal_pos,
            actual_pos=actual_pos,
            u_lateral=lateral_unit,
            u_gap=gap_unit,
            u_yaw=yaw_unit,
            lateral_error_m=lateral,
            gap_m=gap,
            yaw_error_deg=yaw_deg,
            forward_half_extent_m=forward_half_extent,
            yaw_clearance_shift_m=(
                forward_half_extent - nominal.MOVABLE_BLOCK_HALF_SIZE
            ),
            effective_max_seam_opening_m=(
                gap
                + 2.0
                * nominal.MOVABLE_BLOCK_HALF_SIZE
                * abs(math.sin(yaw_rad))
            ),
            downstream_seam_m=spec.downstream_seam_m,
        )
    return draws


def free_body_pose(model, data, body_name: str):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0 or model.body_jntnum[body_id] == 0:
        raise ValueError(f"Missing free body: {body_name}")
    joint_id = int(model.body_jntadr[body_id])
    qadr = int(model.jnt_qposadr[joint_id])
    vadr = int(model.jnt_dofadr[joint_id])
    return (
        data.qpos[qadr:qadr + 3].copy(),
        data.qpos[qadr + 3:qadr + 7].copy(),
        data.qvel[vadr:vadr + 6].copy(),
    )


def body_pair_min_contact_dist(model, data, body_name: str, other_bodies: Iterable[str]):
    block_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    other_ids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in other_bodies
    }
    if block_id < 0 or any(body_id < 0 for body_id in other_ids):
        raise ValueError(
            f"Missing body in penetration check: {body_name}, {tuple(other_bodies)}"
        )
    distances: List[float] = []
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        body1 = int(model.geom_bodyid[int(contact.geom1)])
        body2 = int(model.geom_bodyid[int(contact.geom2)])
        block_is_1 = nominal.body_descends_from(model, body1, block_id)
        block_is_2 = nominal.body_descends_from(model, body2, block_id)
        other_is_1 = any(
            nominal.body_descends_from(model, body1, other_id)
            for other_id in other_ids
        )
        other_is_2 = any(
            nominal.body_descends_from(model, body2, other_id)
            for other_id in other_ids
        )
        if (block_is_1 and other_is_2) or (block_is_2 and other_is_1):
            distances.append(float(contact.dist))
    return min(distances) if distances else None


def target_is_clear_with_yaw(data, draw: PlacementDraw, clearance_m: float) -> bool:
    half_extent = rotated_square_half_extent(
        nominal.MOVABLE_BLOCK_HALF_SIZE,
        math.radians(draw.yaw_error_deg),
    )
    delta = np.abs(data.qpos[:2] - draw.actual_pos[:2])
    return bool(np.any(delta > half_extent + clearance_m))


class PlacementRuntime:
    """Temporarily inject sampled placements into the frozen sequence module."""

    def __init__(self, draws: Dict[int, PlacementDraw], condition_id: str, trial_index: int, trial_seed: int):
        self.draws = draws
        self.condition_id = condition_id
        self.trial_index = trial_index
        self.trial_seed = trial_seed
        self.run_state = nominal.SequenceRunState()
        self.latest_by_body: Dict[str, PlacementDraw] = {}
        self.audit_rows: List[dict] = []
        self._original_place = nominal.place_free_body
        self._original_state_ctor = nominal.SequenceRunState
        self._original_audit = nominal.print_block_motion_audit

    def __enter__(self):
        nominal.SequenceRunState = lambda: self.run_state
        nominal.place_free_body = self.place_free_body
        nominal.print_block_motion_audit = self.print_block_motion_audit
        return self

    def __exit__(self, exc_type, exc_value, exc_tb):
        nominal.place_free_body = self._original_place
        nominal.SequenceRunState = self._original_state_ctor
        nominal.print_block_motion_audit = self._original_audit

    def rollback(self, model, data, viewer, body_name, pos, quat):
        yaw = nominal.get_yaw_from_quat(quat)
        return nominal.relocate_free_body(
            model,
            data,
            viewer,
            body_name,
            pos,
            yaw_rad=yaw,
        )

    def place_free_body(
        self,
        model,
        data,
        viewer,
        body_name,
        pos,
        cfg,
        run_state,
        placement_index,
    ):
        draw = self.draws[placement_index]
        spec = SPEC_BY_INDEX[placement_index]
        requested_pos = np.asarray(pos, dtype=float)
        if body_name != draw.body_name:
            raise RuntimeError(
                f"Placement {placement_index} expected {draw.body_name}, got {body_name}."
            )
        if not np.allclose(requested_pos[:2], draw.nominal_pos[:2], atol=1e-8):
            raise RuntimeError(
                f"Frozen nominal pose changed for placement {placement_index}: "
                f"sequence={requested_pos[:2]}, protocol={draw.nominal_pos[:2]}."
            )

        # Preserve the frozen nominal trajectory bit-for-bit.  Reconstructing
        # a nominal coordinate from seam arithmetic can differ from the
        # literal sequence constant by one floating-point ULP, and this
        # contact-sensitive long sequence can amplify that tiny difference.
        # Exact-zero placements therefore use the original function and the
        # original array object; only genuinely perturbed placements take the
        # injection path below.
        is_exact_nominal = (
            draw.lateral_error_m == 0.0
            and draw.gap_m == 0.0
            and draw.yaw_error_deg == 0.0
        )
        if is_exact_nominal:
            succeeded = self._original_place(
                model,
                data,
                viewer,
                body_name,
                pos,
                cfg,
                run_state,
                placement_index,
            )
            if not succeeded:
                draw.execution_status = "nominal_place_failed"
                return False
            draw.actual_pos = requested_pos.copy()
            draw.executed = True
            draw.execution_status = "placed_nominal_passthrough"
            draw.platform_min_contact_dist_m = body_pair_min_contact_dist(
                model,
                data,
                body_name,
                spec.downstream_bodies,
            )
            self.latest_by_body[body_name] = draw
            return True

        actual_pos = draw.actual_pos.copy()
        actual_pos[2] = requested_pos[2]
        draw.actual_pos = actual_pos

        if run_state.carried_body != body_name:
            draw.execution_status = "wrong_carried_body"
            print(
                f"  Refusing placement {placement_index}/{nominal.HORIZON_PLACEMENTS}: "
                f"carried block is {run_state.carried_body!r}, not {body_name}."
            )
            return False
        if placement_index != run_state.placements + 1:
            draw.execution_status = "wrong_placement_index"
            print(
                f"  Refusing placement {placement_index}/{nominal.HORIZON_PLACEMENTS}: "
                f"next expected index is {run_state.placements + 1}."
            )
            return False
        if not target_is_clear_with_yaw(data, draw, cfg.placement_xy_clearance):
            draw.execution_status = "robot_target_overlap"
            print(
                f"  Refusing noisy placement {placement_index}: robot overlaps "
                "the rotated target footprint."
            )
            return False

        previous_pos, previous_quat, _ = free_body_pose(model, data, body_name)
        if not nominal.relocate_free_body(
            model,
            data,
            viewer,
            body_name,
            actual_pos,
            yaw_rad=math.radians(draw.yaw_error_deg),
        ):
            draw.execution_status = "relocate_failed"
            return False
        if nominal.free_body_touches_robot(model, data, body_name):
            draw.execution_status = "robot_contact_after_placement"
            print(
                f"  Refusing noisy placement {placement_index}: {body_name} "
                "contacts the robot after appearing."
            )
            self.rollback(
                model,
                data,
                viewer,
                body_name,
                previous_pos,
                previous_quat,
            )
            return False

        min_dist = body_pair_min_contact_dist(
            model,
            data,
            body_name,
            spec.downstream_bodies,
        )
        draw.platform_min_contact_dist_m = min_dist
        if min_dist is not None and min_dist < -1e-4:
            draw.execution_status = "initial_platform_penetration"
            print(
                f"  Refusing noisy placement {placement_index}: initial "
                f"platform penetration={min_dist:.6f}m."
            )
            self.rollback(
                model,
                data,
                viewer,
                body_name,
                previous_pos,
                previous_quat,
            )
            return False

        run_state.place(body_name, placement_index)
        draw.executed = True
        draw.execution_status = "placed"
        self.latest_by_body[body_name] = draw
        print(
            f"  placement {placement_index}/{nominal.HORIZON_PLACEMENTS}: "
            f"{body_name} lateral={draw.lateral_error_m:+.4f}m, "
            f"gap={draw.gap_m:.4f}m, yaw={draw.yaw_error_deg:+.2f}deg, "
            f"pose=({actual_pos[0]:.3f}, {actual_pos[1]:.3f}, {actual_pos[2]:.3f})"
        )
        nominal.print_carry_state(run_state)
        return True

    def print_block_motion_audit(self, model, data, body_name, reference_pos, prefix=""):
        draw = self.latest_by_body.get(body_name)
        actual_reference = draw.actual_pos if draw is not None else np.asarray(reference_pos, dtype=float)
        pos, quat, vel = free_body_pose(model, data, body_name)
        roll, pitch, yaw = nominal.quat_to_rpy(quat)
        tilt = math.acos(
            float(np.clip(math.cos(roll) * math.cos(pitch), -1.0, 1.0))
        )
        if draw is not None:
            self.audit_rows.append(
                {
                    "condition_id": self.condition_id,
                    "trial_index": self.trial_index,
                    "trial_seed": self.trial_seed,
                    "placement_index": draw.placement_index,
                    "body_name": body_name,
                    "audit_label": prefix.strip(),
                    "block_x": pos[0],
                    "block_y": pos[1],
                    "block_z": pos[2],
                    "shift_from_actual_xy_m": float(
                        np.linalg.norm(pos[:2] - actual_reference[:2])
                    ),
                    "tilt_deg": math.degrees(tilt),
                    "yaw_deg": math.degrees(yaw),
                    "linear_speed_m_s": float(np.linalg.norm(vel[:3])),
                    "angular_speed_rad_s": float(np.linalg.norm(vel[3:])),
                }
            )
        return self._original_audit(
            model,
            data,
            body_name,
            actual_reference,
            prefix=prefix,
        )


def initialize_trial_data(model, controller, start_y: float):
    data = mujoco.MjData(model)
    controller.reset()
    data.qpos[0:3] = [0.0, start_y, 0.42]
    data.qpos[3:7] = nominal.yaw_quat(math.pi / 2.0)
    data.qpos[7:19] = controller.default_angles
    data.qvel[:] = 0.0
    source_poses = {
        "block1": nominal.BLOCK1_SOURCE_POS,
        "block2": nominal.BLOCK2_SOURCE_POS,
        "block3": nominal.BLOCK3_SOURCE_POS,
    }
    for body_name, source_pos in source_poses.items():
        if not nominal.set_free_body_pose(model, data, body_name, source_pos):
            raise ValueError(f"Could not initialize {body_name} at source pose.")
    mujoco.mj_forward(model, data)
    return data


def last_phase_from_log(log_text: str) -> str:
    phases = re.findall(r"^PHASE\s+([^\r\n]+)$", log_text, flags=re.MULTILINE)
    return phases[-1].strip() if phases else "before_phase_0"


def failure_reason_from_log(log_text: str, success: bool) -> str:
    if success:
        return ""
    candidates = []
    for line in log_text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("Did not ", "Could not ", "Refusing ")):
            candidates.append(stripped)
    return candidates[-1] if candidates else "sequence_returned_false"


def run_trial(
    controller,
    model,
    cfg,
    condition: SweepCondition,
    base_seed: int,
    trial_index: int,
    start_y: float,
    log_path: Path,
):
    trial_seed = base_seed + trial_index
    draws = sample_placement_plan(condition, base_seed, trial_index)
    data = initialize_trial_data(model, controller, start_y)
    runtime = PlacementRuntime(draws, condition.identifier, trial_index, trial_seed)
    captured = io.StringIO()
    start_wall = time.perf_counter()
    success = False
    unexpected_error = None
    try:
        with runtime, contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            success = bool(nominal.run_sequence(controller, model, data, None, cfg))
    except Exception:
        unexpected_error = traceback.format_exc()
        captured.write("\nUNEXPECTED EXCEPTION\n")
        captured.write(unexpected_error)
    wall_time = time.perf_counter() - start_wall
    log_text = captured.getvalue()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(log_text, encoding="utf-8")

    roll, pitch, yaw = nominal.quat_to_rpy(data.qpos[3:7])
    active_noise_draws = [draw for draw in draws.values() if draw.noise_active]
    perturbation_attempted = any(
        draw.execution_status != "not_reached" for draw in active_noise_draws
    )
    perturbation_executed = any(draw.executed for draw in active_noise_draws)
    if success:
        failure_timing = "success"
    elif condition.active_placement is not None and not perturbation_attempted:
        failure_timing = "pre_exposure_failure"
    elif condition.active_placement is not None and not perturbation_executed:
        failure_timing = "placement_rejected"
    elif active_noise_draws:
        failure_timing = "post_exposure_failure"
    else:
        failure_timing = "baseline_failure"
    trial_row = {
        "condition_id": condition.identifier,
        "family": condition.family,
        "active_placement": (
            "" if condition.active_placement is None else condition.active_placement
        ),
        "active_variable": condition.active_variable,
        "lateral_amplitude_cm": condition.lateral_amplitude_m * 100.0,
        "gap_amplitude_cm": condition.gap_amplitude_m * 100.0,
        "yaw_amplitude_deg": condition.yaw_amplitude_deg,
        "trial_index": trial_index,
        "trial_seed": trial_seed,
        "sequence_success": success,
        "failure_phase": "" if success else last_phase_from_log(log_text),
        "failure_reason": (
            "unexpected_exception"
            if unexpected_error is not None
            else failure_reason_from_log(log_text, success)
        ),
        "placements_completed": runtime.run_state.placements,
        "carry_final": runtime.run_state.carried_body or "",
        "sim_time_s": float(data.time),
        "wall_time_s": wall_time,
        "final_base_x": float(data.qpos[0]),
        "final_base_y": float(data.qpos[1]),
        "final_base_z": float(data.qpos[2]),
        "final_roll_deg": math.degrees(roll),
        "final_pitch_deg": math.degrees(pitch),
        "final_yaw_deg": math.degrees(yaw),
        "placement_events_executed": sum(draw.executed for draw in draws.values()),
        "perturbation_attempted": perturbation_attempted,
        "perturbation_executed": perturbation_executed,
        "failure_timing": failure_timing,
        "log_path": str(log_path.relative_to(REPO_ROOT)),
    }
    placement_rows = []
    for index in sorted(draws):
        draw = draws[index]
        placement_rows.append(
            {
                "condition_id": condition.identifier,
                "trial_index": trial_index,
                "trial_seed": trial_seed,
                "placement_index": draw.placement_index,
                "body_name": draw.body_name,
                "travel_axis": draw.travel_axis,
                "noise_active": draw.noise_active,
                "active_variable": draw.active_variable,
                "nominal_x": draw.nominal_pos[0],
                "nominal_y": draw.nominal_pos[1],
                "nominal_z": draw.nominal_pos[2],
                "actual_x": draw.actual_pos[0],
                "actual_y": draw.actual_pos[1],
                "actual_z": draw.actual_pos[2],
                "u_lateral": draw.u_lateral,
                "u_gap": draw.u_gap,
                "u_yaw": draw.u_yaw,
                "lateral_error_m": draw.lateral_error_m,
                "gap_m": draw.gap_m,
                "yaw_error_deg": draw.yaw_error_deg,
                "forward_half_extent_m": draw.forward_half_extent_m,
                "yaw_clearance_shift_m": draw.yaw_clearance_shift_m,
                "effective_max_seam_opening_m": draw.effective_max_seam_opening_m,
                "downstream_seam_m": draw.downstream_seam_m,
                "executed": draw.executed,
                "execution_status": draw.execution_status,
                "platform_min_contact_dist_m": (
                    ""
                    if draw.platform_min_contact_dist_m is None
                    else draw.platform_min_contact_dist_m
                ),
            }
        )
    return trial_row, placement_rows, runtime.audit_rows, unexpected_error


def append_rows(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())


def read_completed_keys(path: Path):
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            (row["condition_id"], int(row["trial_index"]))
            for row in csv.DictReader(handle)
        }


def guard_output_directory(output_dir: Path, manifest_path: Path, resume: bool):
    """Fail closed around paused or orphaned campaign artifacts."""
    paused_marker = output_dir / "PAUSED_README.md"
    if paused_marker.exists():
        raise RuntimeError(
            f"Output directory is marked as paused and immutable: {paused_marker}"
        )
    if manifest_path.exists():
        return
    orphan_names = (
        "trials.partial.csv",
        "placements.partial.csv",
        "audits.partial.csv",
        "trials.csv",
        "placements.csv",
        "audits.csv",
        "summary.json",
    )
    orphans = [output_dir / name for name in orphan_names if (output_dir / name).exists()]
    if orphans:
        raise RuntimeError(
            "Output directory contains result artifacts but no manifest: "
            + ", ".join(str(path) for path in orphans)
        )
    if resume:
        raise FileNotFoundError(
            f"Cannot resume because the campaign manifest is missing: {manifest_path}"
        )


def prune_uncommitted_detail_rows(
    path: Path,
    fieldnames: Sequence[str],
    committed_keys,
):
    """Drop detail rows left before the trial commit marker was written."""
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    kept = [
        row
        for row in rows
        if (row["condition_id"], int(row["trial_index"])) in committed_keys
    ]
    removed = len(rows) - len(kept)
    if not removed:
        return 0
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(kept)
        handle.flush()
        os.fsync(handle.fileno())
    temporary_path.replace(path)
    return removed


def validate_placement_ledger(
    committed_keys,
    *placement_paths: Path,
):
    indices_by_key: Dict[Tuple[str, int], List[int]] = {}
    for path in placement_paths:
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (row["condition_id"], int(row["trial_index"]))
                indices_by_key.setdefault(key, []).append(int(row["placement_index"]))
    expected_indices = set(range(1, nominal.HORIZON_PLACEMENTS + 1))
    malformed = {
        key: indices_by_key.get(key, [])
        for key in committed_keys
        if len(indices_by_key.get(key, [])) != nominal.HORIZON_PLACEMENTS
        or set(indices_by_key.get(key, [])) != expected_indices
    }
    if malformed:
        preview = ", ".join(
            f"{key[0]}/{key[1]}={indices}"
            for key, indices in sorted(malformed.items())[:10]
        )
        raise RuntimeError(
            "Committed trial ledger has incomplete placement details "
            f"(expected indices {sorted(expected_indices)}): {preview}"
        )


def read_trial_rows(*paths: Path):
    rows = []
    for path in paths:
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def condition_to_dict(condition: SweepCondition):
    result = asdict(condition)
    result["lateral_amplitude_cm"] = condition.lateral_amplitude_m * 100.0
    result["gap_amplitude_cm"] = condition.gap_amplitude_m * 100.0
    return result


def protocol_payload(args, schedule, arena_xml: Path, policy_path: Path):
    nominal_script = REPO_ROOT / "sequence_h5_reviewer_single_carry_04m.py"
    payload = {
        "protocol": "H5_04m_single_placement_single_variable_attribution_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "suite": args.suite,
        "base_seed": args.seed,
        "expected_trials": sum(item.trials for item in schedule),
        "conditions": [condition_to_dict(item) for item in schedule],
        "placement_specs": [asdict(item) for item in PLACEMENT_SPECS],
        "randomization": {
            "rng": "numpy.random.PCG64(base_seed + trial_index)",
            "draw_order": "placement 1..5; lateral U(-1,1), gap U(0,1), yaw U(-1,1)",
            "paired_across_amplitudes": True,
            "attribution_mode": {
                "one_active_placement_per_condition": True,
                "one_active_variable_per_condition": True,
                "same_variable_and_trial_share_normalized_draw_across_placements": True,
                "inactive_placements": "bit-exact frozen nominal passthrough",
            },
            "placements_1_to_4": {
                "lateral": "U(-A,A)",
                "gap": "U(0,A)",
                "yaw": "U(-B,B)",
                "rotated_extent_adjustment": True,
            },
            "placement_5": {
                "lateral": "U(-A,A)",
                "gap": 0.0,
                "yaw_deg": 0.0,
                "reason": "0.4m block exactly fills a 0.4m two-sided gap",
            },
            "all_five_draws_presampled_before_trial": True,
            "robot_motion_noise": False,
            "z_noise": False,
            "mass_noise": False,
            "friction_noise": False,
        },
        "fixed_runtime": {
            "friction": args.friction,
            "friction_scope": args.friction_scope,
            "policy": args.policy,
            "ang_vel_frame": args.ang_vel_frame,
            "sequence_profile": "robotlab",
            "start_y": args.start_y,
        },
        "success_rule": (
            "sequence script returns true, reaches SEQUENCE COMPLETE, "
            "completes placements 5/5, carry empty, and reaches final plane4"
        ),
        "artifacts": {
            "nominal_sequence": {
                "path": str(nominal_script.relative_to(REPO_ROOT)),
                "sha256": sha256_file(nominal_script),
            },
            "arena_xml": {
                "path": str(arena_xml.relative_to(REPO_ROOT)),
                "sha256": sha256_file(arena_xml),
            },
            "policy": {
                "path": str(policy_path),
                "sha256": sha256_file(policy_path),
            },
            "runner": {
                "path": str(Path(__file__).resolve().relative_to(REPO_ROOT)),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
        },
        "environment": {
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
    }
    immutable = dict(payload)
    immutable.pop("created_utc", None)
    payload["protocol_hash"] = hashlib.sha256(
        json.dumps(immutable, sort_keys=True).encode("utf-8")
    ).hexdigest().upper()
    return payload


def resolve_policy_path(policy: str) -> Path:
    candidate = Path(policy)
    if candidate.is_absolute():
        return candidate.resolve()
    return (
        REPO_ROOT
        / "go2_rl_gym"
        / "deploy"
        / "pre_train"
        / "go2"
        / policy
    ).resolve()


def write_or_validate_manifest(path: Path, payload: dict, resume: bool):
    if path.exists():
        if not resume:
            raise FileExistsError(
                f"Manifest already exists: {path}. Use --resume or a new output directory."
            )
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("protocol_hash") != payload.get("protocol_hash"):
            raise RuntimeError(
                "Existing manifest protocol_hash does not match this invocation."
            )
        return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054):
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    spread = z * math.sqrt(
        p * (1.0 - p) / total + z * z / (4.0 * total * total)
    ) / denominator
    return max(0.0, center - spread), min(1.0, center + spread)


def summarize_trials(trial_csv: Path, schedule: Sequence[SweepCondition]):
    with trial_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "conditions": [],
    }
    for condition in schedule:
        selected = [row for row in rows if row["condition_id"] == condition.identifier]
        successes = sum(row["sequence_success"].strip().lower() == "true" for row in selected)
        attempted = sum(
            row.get("perturbation_attempted", "").strip().lower() == "true"
            for row in selected
        )
        executed = sum(
            row.get("perturbation_executed", "").strip().lower() == "true"
            for row in selected
        )
        pre_exposure_failures = sum(
            row.get("failure_timing", "") == "pre_exposure_failure"
            for row in selected
        )
        low, high = wilson_interval(successes, len(selected))
        conditional_low, conditional_high = wilson_interval(successes, attempted)
        failure_phases: Dict[str, int] = {}
        for row in selected:
            if row["sequence_success"].strip().lower() == "true":
                continue
            phase = row["failure_phase"] or "unknown"
            failure_phases[phase] = failure_phases.get(phase, 0) + 1
        summary["conditions"].append(
            {
                "condition_id": condition.identifier,
                "successes": successes,
                "trials": len(selected),
                "success_rate": successes / len(selected) if selected else None,
                "wilson_95_low": low,
                "wilson_95_high": high,
                "perturbation_attempted_trials": attempted,
                "perturbation_executed_trials": executed,
                "pre_exposure_failures": pre_exposure_failures,
                "post_exposure_success_rate": (
                    successes / attempted if attempted else None
                ),
                "post_exposure_wilson_95_low": conditional_low,
                "post_exposure_wilson_95_high": conditional_high,
                "first_failure_phases": dict(sorted(failure_phases.items())),
            }
        )
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Run the H=5 0.4m one-placement/one-variable attribution campaign."
        )
    )
    parser.add_argument(
        "--suite",
        choices=(
            "nominal",
            "attribution_mild",
            "attribution_smoke",
        ),
        default="attribution_mild",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--trials-per-condition", type=int, default=30)
    parser.add_argument("--nominal-trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--friction", type=float, default=3.0)
    parser.add_argument(
        "--friction-scope",
        choices=("arena", "global"),
        default="arena",
    )
    parser.add_argument(
        "--policy",
        default="go2_moe_cts_v3.3_185k_0.6828_robotlab.pt",
    )
    parser.add_argument("--ang-vel-frame", choices=("raw", "local"), default="raw")
    parser.add_argument("--start-y", type=float, default=-2.8)
    parser.add_argument(
        "--condition",
        action="append",
        default=[],
        help="Run only the named condition; repeat to select multiple conditions.",
    )
    return parser


def validate_args(args, schedule):
    if args.friction < 0.0:
        raise ValueError("--friction must be non-negative.")
    available = {condition.identifier for condition in schedule}
    missing = set(args.condition) - available
    if missing:
        raise ValueError(f"Unknown condition selection: {sorted(missing)}")
    if args.condition:
        schedule = tuple(
            condition for condition in schedule if condition.identifier in args.condition
        )
    if not schedule:
        raise ValueError("The selected schedule is empty.")
    for condition in schedule:
        if condition.lateral_amplitude_m > 0.10 + 1e-12:
            raise ValueError("Placement 5 lateral noise must not exceed 10 cm.")
    return schedule


def print_schedule(args, schedule):
    total = sum(condition.trials for condition in schedule)
    print("H=5 0.4m single-placement/single-variable attribution campaign")
    print(f"  suite={args.suite}, base_seed={args.seed}")
    print(
        f"  fixed robot/controller: start_y={args.start_y:.2f}, "
        f"friction={args.friction:.2f}/{args.friction_scope}"
    )
    print(f"  cells={len(schedule)}, total_trials={total}")
    for index, condition in enumerate(schedule, start=1):
        print(
            f"  {index:02d}. {condition.identifier}: n={condition.trials}, "
            f"lateral=+/-{condition.lateral_amplitude_m * 100:.0f}cm, "
            f"gap=0..{condition.gap_amplitude_m * 100:.0f}cm, "
            f"yaw=+/-{condition.yaw_amplitude_deg:.0f}deg, "
            f"active=p{condition.active_placement or 'all'}/{condition.active_variable}"
        )
    print("  placement 5: lateral only; gap=0 and yaw=0")


def main():
    args = build_parser().parse_args()
    schedule = validate_args(
        args,
        build_schedule(args.suite, args.trials_per_condition, args.nominal_trials),
    )
    print_schedule(args, schedule)
    if args.dry_run:
        for condition in schedule:
            draws = sample_placement_plan(condition, args.seed, 0)
            print(f"\nSAMPLE {condition.identifier} trial=0")
            for draw in draws.values():
                print(
                    f"  #{draw.placement_index} {draw.body_name}: "
                    f"lateral={draw.lateral_error_m:+.4f}m "
                    f"gap={draw.gap_m:.4f}m yaw={draw.yaw_error_deg:+.2f}deg "
                    f"pose={draw.actual_pos.tolist()}"
                )
        return

    output_dir = args.output_dir.resolve()
    arena_xml = (
        REPO_ROOT
        / "go2_rl_gym"
        / "resources"
        / "robots"
        / "go2"
        / nominal.ARENA_XML_NAME
    ).resolve()
    policy_path = resolve_policy_path(args.policy)
    if not arena_xml.exists():
        raise FileNotFoundError(arena_xml)
    if not policy_path.exists():
        raise FileNotFoundError(policy_path)
    payload = protocol_payload(args, schedule, arena_xml, policy_path)
    manifest_path = output_dir / "campaign_manifest.json"
    guard_output_directory(output_dir, manifest_path, args.resume)
    write_or_validate_manifest(manifest_path, payload, args.resume)

    trials_partial = output_dir / "trials.partial.csv"
    placements_partial = output_dir / "placements.partial.csv"
    audits_partial = output_dir / "audits.partial.csv"
    completed_keys = read_completed_keys(trials_partial)
    if (output_dir / "trials.csv").exists():
        if not args.resume:
            raise FileExistsError(output_dir / "trials.csv")
        completed_keys |= read_completed_keys(output_dir / "trials.csv")
    removed_placements = prune_uncommitted_detail_rows(
        placements_partial,
        PLACEMENT_FIELDS,
        completed_keys,
    )
    removed_audits = prune_uncommitted_detail_rows(
        audits_partial,
        AUDIT_FIELDS,
        completed_keys,
    )
    if removed_placements or removed_audits:
        print(
            "RECOVERY: discarded uncommitted detail rows "
            f"(placements={removed_placements}, audits={removed_audits})."
        )
    validate_placement_ledger(
        completed_keys,
        placements_partial,
        output_dir / "placements.csv",
    )

    cfg, resolved_profile = nominal.select_sequence_config(
        nominal.CFG,
        args.policy,
        "robotlab",
    )
    if resolved_profile != "robotlab":
        raise ValueError("Placement campaign requires the frozen robotlab profile.")
    print("Loading policy and model once; controller/data reset before every trial...")
    controller = nominal.create_go2_controller(
        repo_path=nominal.GO2_RL_GYM_ROOT,
        policy_name=args.policy,
        task="mujoco",
        ang_vel_frame=args.ang_vel_frame,
    )
    model = mujoco.MjModel.from_xml_path(str(arena_xml))
    if not np.isclose(model.opt.timestep, nominal.SIM_DT):
        raise ValueError(
            f"Model timestep {model.opt.timestep} != {nominal.SIM_DT}."
        )
    if args.friction_scope == "global":
        friction_geoms = nominal.set_global_sliding_friction(model, args.friction)
    else:
        friction_geoms = nominal.set_arena_sliding_friction(model, args.friction)
    print(f"Friction applied to {friction_geoms} collision-enabled geoms.")

    total = sum(condition.trials for condition in schedule)
    completed_now = 0
    ordinal = 0
    for condition in schedule:
        for trial_index in range(condition.trials):
            ordinal += 1
            key = (condition.identifier, trial_index)
            if key in completed_keys:
                print(
                    f"SKIP {ordinal}/{total} {condition.identifier} "
                    f"trial={trial_index}: already recorded"
                )
                continue
            trial_seed = args.seed + trial_index
            log_path = (
                output_dir
                / "logs"
                / condition.identifier
                / f"trial_{trial_index:03d}_seed_{trial_seed}.log"
            )
            print(
                f"RUN {ordinal}/{total} {condition.identifier} "
                f"trial={trial_index} seed={trial_seed}"
            )
            trial_row, placement_rows, audit_rows, unexpected_error = run_trial(
                controller,
                model,
                cfg,
                condition,
                args.seed,
                trial_index,
                args.start_y,
                log_path,
            )
            # Detail rows land first.  The trial row is the commit marker used
            # by --resume; a crash before it is written leaves only removable
            # uncommitted detail rows, never a falsely complete trial.
            append_rows(placements_partial, PLACEMENT_FIELDS, placement_rows)
            append_rows(audits_partial, AUDIT_FIELDS, audit_rows)
            append_rows(trials_partial, TRIAL_FIELDS, [trial_row])
            completed_now += 1
            print(
                f"DONE {condition.identifier} trial={trial_index}: "
                f"success={trial_row['sequence_success']} "
                f"phase={trial_row['failure_phase'] or 'complete'} "
                f"placements={trial_row['placements_completed']}/5 "
                f"sim={trial_row['sim_time_s']:.2f}s "
                f"wall={trial_row['wall_time_s']:.2f}s"
            )
            if unexpected_error is not None:
                print(
                    f"UNEXPECTED ERROR: campaign stopped after preserving partial outputs; "
                    f"see {log_path}"
                )
                raise RuntimeError(
                    f"Unexpected trial exception in {condition.identifier}/{trial_index}"
                )

        if condition.family == "nominal":
            nominal_rows = [
                row
                for row in read_trial_rows(
                    trials_partial,
                    output_dir / "trials.csv",
                )
                if row["condition_id"] == condition.identifier
            ]
            nominal_successes = sum(
                row["sequence_success"].strip().lower() == "true"
                for row in nominal_rows
            )
            if len(nominal_rows) != condition.trials:
                raise RuntimeError(
                    "Nominal gate has an incomplete trial ledger: "
                    f"{len(nominal_rows)}/{condition.trials}."
                )
            print(
                f"NOMINAL GATE: {nominal_successes}/{condition.trials} "
                "complete sequences"
            )
            if nominal_successes != condition.trials:
                raise RuntimeError(
                    "Nominal gate failed. Placement-noise cells were not started; "
                    "inspect the preserved partial outputs."
                )

    expected_keys = {
        (condition.identifier, trial_index)
        for condition in schedule
        for trial_index in range(condition.trials)
    }
    final_keys = read_completed_keys(trials_partial) | read_completed_keys(
        output_dir / "trials.csv"
    )
    if not expected_keys.issubset(final_keys):
        missing = sorted(expected_keys - final_keys)
        raise RuntimeError(f"Campaign ended with missing trials: {missing[:10]}")
    validate_placement_ledger(
        final_keys,
        placements_partial,
        output_dir / "placements.csv",
    )

    for partial_name, final_name in (
        ("trials.partial.csv", "trials.csv"),
        ("placements.partial.csv", "placements.csv"),
        ("audits.partial.csv", "audits.csv"),
    ):
        partial_path = output_dir / partial_name
        final_path = output_dir / final_name
        if partial_path.exists():
            if final_path.exists():
                raise RuntimeError(
                    f"Both partial and final outputs exist: {partial_path}, {final_path}"
                )
            partial_path.replace(final_path)

    summary = summarize_trials(output_dir / "trials.csv", schedule)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\nCAMPAIGN COMPLETE")
    print(f"  newly run trials: {completed_now}")
    for item in summary["conditions"]:
        print(
            f"  {item['condition_id']}: {item['successes']}/{item['trials']} "
            f"({100.0 * item['success_rate']:.1f}%)"
        )
    print(f"  outputs: {output_dir}")


if __name__ == "__main__":
    main()
