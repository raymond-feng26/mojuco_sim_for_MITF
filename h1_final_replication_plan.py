"""Minimal matched-seed replications required before the H=1 summary."""

from dataclasses import dataclass


MIDDLE_HEIGHT_ID = "u14p5_p29"


@dataclass(frozen=True)
class MassEndpointCondition:
    mass_kg: float
    condition_token: str
    block_side_m: float = 0.60
    height_case: str = MIDDLE_HEIGHT_ID
    seed_start: int = 2000
    num_trials: int = 30


@dataclass(frozen=True)
class SizeYawZeroCondition:
    block_side_m: float
    condition_token: str
    block_mass_kg: float = 5.0
    height_case: str = MIDDLE_HEIGHT_ID
    forced_block_yaw_deg: float = 0.0
    seed_start: int = 1000
    num_trials: int = 30


MASS_ENDPOINT_CONDITIONS = (
    MassEndpointCondition(0.50, "m0p50kg"),
    MassEndpointCondition(1.00, "m1p00kg"),
)


SIZE_YAW0_CONDITIONS = (
    SizeYawZeroCondition(0.40, "s40cm"),
    SizeYawZeroCondition(0.60, "s60cm"),
    SizeYawZeroCondition(0.80, "s80cm"),
)


def build_mass_endpoint_schedule():
    return MASS_ENDPOINT_CONDITIONS


def build_size_yaw0_schedule():
    return SIZE_YAW0_CONDITIONS
