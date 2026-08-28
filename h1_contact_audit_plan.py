"""Declarative 15-run contact audit matrix for the H=1 experiment."""

from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class AuditCase:
    identifier: str
    results_dir: str
    condition_id: str
    seed: int
    purpose: str


@dataclass(frozen=True)
class AuditVariant:
    identifier: str
    forced_block_yaw_deg: float | None
    timestep_s: float | None
    control_decimation: int | None
    purpose: str


AUDIT_CASES = (
    AuditCase(
        "s80_repeat_failure",
        "diagnostics/h1_v2/followup_campaign_2026-08-05",
        "u14p5_p29__size_mass_s80cm_m5p0kg",
        1020,
        "Repeated 0.8 m failure across masses; test seam geometry first.",
    ),
    AuditCase(
        "s80_rear_seam_failure",
        "diagnostics/h1_v2/followup_campaign_2026-08-05",
        "u15_p30__size_mass_s80cm_m5p0kg",
        1004,
        "Rear-leg seam/contact failure at the hardest height.",
    ),
    AuditCase(
        "s80_light_topple",
        "diagnostics/h1_v2/followup_campaign_2026-08-05",
        "u14p5_p29__size_mass_s80cm_m0p5kg",
        1005,
        "Large final motion of a light block.",
    ),
    AuditCase(
        "s60_success_control",
        "diagnostics/h1_v2/followup_campaign_2026-08-05",
        "u14p5_p29__size_mass_s60cm_m1p0kg",
        1015,
        "Successful 0.6 m control with transient block motion.",
    ),
    AuditCase(
        "old_side80_seed19_wedge",
        "diagnostics/h1_v2/bridge_campaign_2026-08-04",
        "u14p5_p29__side_80cm",
        19,
        "Viewer-confirmed rear-leg seam catch and block rocking.",
    ),
    AuditCase(
        "old_joint_mild_seed6_drag",
        "diagnostics/h1_v2/bridge_campaign_2026-08-04",
        "u14p5_p29__joint_mild",
        6,
        "Viewer-confirmed rear-leg penetration and 64.5 cm block drag.",
    ),
    AuditCase(
        "friction020_explosion",
        "diagnostics/h1_v2/bridge_campaign_2026-08-04",
        "u13p5_p27__friction_020",
        0,
        "Visually explosive low-friction episode.",
    ),
)


AUDIT_VARIANTS = (
    AuditVariant("baseline", None, None, None, "Exact recorded replay."),
    AuditVariant("yaw0", 0.0, None, None, "Remove only the yaw-created seam wedge."),
    AuditVariant("dt1ms", None, 0.001, 20, "Halve timestep while preserving the 50 Hz policy rate."),
)


def build_audit_schedule():
    return tuple(product(AUDIT_CASES, AUDIT_VARIANTS))

