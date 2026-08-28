"""Pure helpers and MuJoCo adapters for H=1 contact diagnostics.

The pure functions in this module are intentionally importable without MuJoCo
or Torch so the experiment plan and its bookkeeping can be tested in the
bundled workspace runtime.
"""

import math
from dataclasses import asdict, dataclass

import numpy as np


CALF_BODIES = {"FL_calf", "FR_calf", "RL_calf", "RR_calf"}
TARGET_SURFACES = {
    "test_block_geom": "block",
    "goal_platform_geom": "platform",
}


@dataclass
class ContactDiagnostics:
    calf_block_contact_samples: int = 0
    calf_platform_contact_samples: int = 0
    min_calf_block_contact_dist_m: float = math.inf
    min_calf_platform_contact_dist_m: float = math.inf
    max_calf_block_penetration_m: float = 0.0
    max_calf_platform_penetration_m: float = 0.0
    max_calf_block_normal_force_n: float = 0.0
    max_calf_platform_normal_force_n: float = 0.0
    max_abs_qacc: float = 0.0
    max_abs_qvel: float = 0.0
    max_abs_ctrl: float = 0.0

    def csv_values(self):
        values = asdict(self)
        for key in (
            "min_calf_block_contact_dist_m",
            "min_calf_platform_contact_dist_m",
        ):
            if not math.isfinite(values[key]):
                values[key] = math.nan
        return values


def effective_max_seam_opening(block_side_m, placement_gap_m, block_yaw_deg):
    """Largest local block/platform opening induced by a rotated square block.

    The runner keeps the nearest rotated corner ``placement_gap_m`` from the
    platform. Across the full side, yaw creates an additional wedge of
    ``side * abs(sin(yaw))``.
    """
    side = float(block_side_m)
    gap = float(placement_gap_m)
    if side <= 0.0:
        raise ValueError("block_side_m must be positive")
    if gap < 0.0:
        raise ValueError("placement_gap_m must be non-negative")
    return gap + side * abs(math.sin(math.radians(float(block_yaw_deg))))


def preserved_control_decimation(current_decimation, current_timestep_s, new_timestep_s):
    """Keep the policy update period constant when physics timestep changes."""
    if current_decimation <= 0 or current_timestep_s <= 0.0 or new_timestep_s <= 0.0:
        raise ValueError("decimation and timesteps must be positive")
    control_period_s = int(current_decimation) * float(current_timestep_s)
    return max(1, int(round(control_period_s / float(new_timestep_s))))


def classify_calf_surface_pair(geom1_name, body1_name, geom2_name, body2_name):
    """Return ``(surface, calf body)`` for a target calf/surface contact."""
    if geom1_name in TARGET_SURFACES and body2_name in CALF_BODIES:
        return TARGET_SURFACES[geom1_name], body2_name
    if geom2_name in TARGET_SURFACES and body1_name in CALF_BODIES:
        return TARGET_SURFACES[geom2_name], body1_name
    return None


def update_contact_sample(stats, surface, contact_distance_m, normal_force_n):
    if surface not in ("block", "platform"):
        raise ValueError(f"Unsupported diagnostic surface: {surface}")
    distance = float(contact_distance_m)
    force = abs(float(normal_force_n))
    prefix = f"calf_{surface}"
    count_name = f"{prefix}_contact_samples"
    min_name = f"min_{prefix}_contact_dist_m"
    penetration_name = f"max_{prefix}_penetration_m"
    force_name = f"max_{prefix}_normal_force_n"
    setattr(stats, count_name, getattr(stats, count_name) + 1)
    setattr(stats, min_name, min(getattr(stats, min_name), distance))
    setattr(stats, penetration_name, max(getattr(stats, penetration_name), max(0.0, -distance)))
    setattr(stats, force_name, max(getattr(stats, force_name), force))


def _finite_abs_max(values):
    result = 0.0
    for value in values:
        number = float(value)
        if math.isfinite(number):
            result = max(result, abs(number))
    return result


def update_state_extrema(stats, qacc, qvel, ctrl):
    stats.max_abs_qacc = max(stats.max_abs_qacc, _finite_abs_max(qacc))
    stats.max_abs_qvel = max(stats.max_abs_qvel, _finite_abs_max(qvel))
    stats.max_abs_ctrl = max(stats.max_abs_ctrl, _finite_abs_max(ctrl))


def update_from_mujoco(model, data, stats, mujoco_module):
    """Collect one simulation step of calf/surface contact and state extrema."""
    update_state_extrema(stats, data.qacc, data.qvel, data.ctrl)
    object_type = mujoco_module.mjtObj
    for index in range(data.ncon):
        contact = data.contact[index]
        if int(contact.efc_address) < 0:
            continue
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        body1 = int(model.geom_bodyid[geom1])
        body2 = int(model.geom_bodyid[geom2])
        geom1_name = mujoco_module.mj_id2name(model, object_type.mjOBJ_GEOM, geom1)
        geom2_name = mujoco_module.mj_id2name(model, object_type.mjOBJ_GEOM, geom2)
        body1_name = mujoco_module.mj_id2name(model, object_type.mjOBJ_BODY, body1)
        body2_name = mujoco_module.mj_id2name(model, object_type.mjOBJ_BODY, body2)
        pair = classify_calf_surface_pair(
            geom1_name,
            body1_name,
            geom2_name,
            body2_name,
        )
        if pair is None:
            continue
        force = np.zeros(6, dtype=np.float64)
        mujoco_module.mj_contactForce(model, data, index, force)
        surface, _ = pair
        update_contact_sample(stats, surface, float(contact.dist), force[0])

