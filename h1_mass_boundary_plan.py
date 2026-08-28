"""Declarative mass cells filling the completed 0.5-to-1.0 kg gap."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MassBoundaryCondition:
    mass_kg: float
    condition_token: str
    block_side_m: float = 0.60
    height_case: str = "u14p5_p29"
    seed_start: int = 2000
    num_trials: int = 30


MASS_CONDITIONS = (
    MassBoundaryCondition(0.60, "m0p60kg"),
    MassBoundaryCondition(0.75, "m0p75kg"),
    MassBoundaryCondition(0.90, "m0p90kg"),
)


def build_mass_boundary_schedule():
    return MASS_CONDITIONS

