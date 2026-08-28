"""Fill the 0.5-to-1.0 kg mass gap for the middle H=1 bridge geometry."""

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict

import h1_bridge_campaign as campaign
import h1_final_replication_plan as final_plan
import h1_followup_campaign as followup
import h1_mass_boundary_plan as boundary_plan
import h1_physics_runner as h1


DEFAULT_OUTPUT_DIR = os.path.join(
    os.path.dirname(__file__),
    "diagnostics",
    "h1_v2",
    "mass_boundary_2026-08-07",
)
DEFAULT_ENDPOINT_OUTPUT_DIR = os.path.join(
    os.path.dirname(__file__),
    "diagnostics",
    "h1_v2",
    "mass_endpoints_seed2000_2026-08-07",
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run the H=1 mass-boundary sweep or matched-seed endpoints."
    )
    parser.add_argument("--xml", default=campaign.DEFAULT_XML)
    parser.add_argument("--policy", default=h1.DEFAULT_POLICY)
    parser.add_argument("--ang-vel-frame", choices=["raw", "local"], default="raw")
    parser.add_argument(
        "--suite",
        choices=("boundary", "endpoints"),
        default="boundary",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--num-trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--duration", type=float, default=7.0)
    parser.add_argument("--max-trial-wall-time-s", type=float, default=180.0)
    parser.add_argument("--speed", type=float, default=0.9)
    parser.add_argument("--hold-time", type=float, default=0.35)
    parser.add_argument("--target-yaw-deg", type=float, default=90.0)
    parser.add_argument("--success-yaw-limit-deg", type=float, default=20.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show-trial-logs", action="store_true")
    parser.add_argument("--trial-progress-every", type=int, default=1)
    return parser


def height_case():
    return next(
        item for item in campaign.HEIGHT_CASES if item.identifier == "u14p5_p29"
    )


def condition_from_plan(item, condition_prefix="mass_boundary", family="mass_boundary"):
    return campaign.condition(
        f"{condition_prefix}_s60cm_{item.condition_token}",
        family,
        block_side=item.block_side_m,
        block_mass=item.mass_kg,
        block_mass_range=[0.9 * item.mass_kg, 1.1 * item.mass_kg],
    )


def build_schedule(suite="boundary"):
    height = height_case()
    if suite == "boundary":
        items = boundary_plan.build_mass_boundary_schedule()
        condition_prefix = "mass_boundary"
        family = "mass_boundary"
    elif suite == "endpoints":
        items = final_plan.build_mass_endpoint_schedule()
        condition_prefix = "mass_endpoint"
        family = "mass_endpoint_replication"
    else:
        raise ValueError(f"Unknown mass suite: {suite}")
    return tuple(
        (height, condition_from_plan(item, condition_prefix, family))
        for item in items
    )


def expected_manifest(args, schedule):
    nominal_masses = [
        condition.overrides["block_mass"] for _, condition in schedule
    ]
    if args.suite == "endpoints":
        return {
            "experiment": "H=1 matched-seed mass endpoint replication",
            "trials_per_condition": args.num_trials,
            "base_seed": args.seed,
            "height_cases": [asdict(height_case())],
            "mild_nuisance": campaign.MILD_NUISANCE,
            "conditions": [asdict(condition) for _, condition in schedule],
            "design_notes": {
                "block_side_m": 0.60,
                "nominal_masses_kg": nominal_masses,
                "mass_randomization": "+/-10% independently per trial",
                "matched_to": "mass_boundary_2026-08-07 seeds 2000-2029",
                "primary_success": "continuation success with final block shift <=5cm and final tilt <=10deg",
                "height_5_included": False,
            },
        }
    return {
        "experiment": "H=1 middle-height 0.5-to-1.0 kg mass-boundary sweep",
        "trials_per_condition": args.num_trials,
        "base_seed": args.seed,
        "height_cases": [asdict(height_case())],
        "mild_nuisance": campaign.MILD_NUISANCE,
        "conditions": [asdict(condition) for _, condition in schedule],
        "design_notes": {
            "block_side_m": 0.60,
            "nominal_masses_kg": [0.60, 0.75, 0.90],
            "mass_randomization": "+/-10% independently per trial",
            "source_gap": "completed campaign tested only 0.5 and 1.0 kg",
            "primary_success": "continuation success with final block shift <=5cm and final tilt <=10deg",
            "height_5_included": False,
        },
    }


def write_or_validate_manifest(args, schedule):
    path = os.path.join(args.output_dir, "campaign_manifest.json")
    expected = expected_manifest(args, schedule)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != expected:
            raise RuntimeError(f"Existing mass-boundary manifest does not match: {path}")
        if not args.resume:
            raise FileExistsError(f"Manifest already exists: {path}. Use --resume.")
        return
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(expected, handle, indent=2)
        handle.write("\n")


def final_stable_count(path):
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    count = 0
    for row in rows:
        continuation = campaign.continuation_from_row(row)
        final_shifted = campaign.bool_value(row.get("block_final_shifted", False))
        final_tipped = campaign.bool_value(row.get("block_final_tipped", False))
        count += continuation and not final_shifted and not final_tipped
    return int(count), len(rows)


def print_schedule(args, schedule):
    print(f"H=1 mass campaign suite={args.suite}")
    print("  height=u14p5_p29, side=0.60m")
    print(f"  cells={len(schedule)}, trials_per_cell={args.num_trials}")
    print(f"  total_trials={len(schedule) * args.num_trials}, seeds={args.seed}-{args.seed + args.num_trials - 1}")
    for index, (height, condition) in enumerate(schedule, start=1):
        mass_range = condition.overrides["block_mass_range"]
        print(
            f"  {index}. {height.identifier}__{condition.identifier}: "
            f"nominal={condition.overrides['block_mass']:.2f}kg, "
            f"sampled=[{mass_range[0]:.3f}, {mass_range[1]:.3f}]kg"
        )


def main():
    args = build_parser().parse_args()
    if args.output_dir is None:
        args.output_dir = (
            DEFAULT_ENDPOINT_OUTPUT_DIR
            if args.suite == "endpoints"
            else DEFAULT_OUTPUT_DIR
        )
    if args.num_trials <= 0:
        raise ValueError("--num-trials must be positive.")
    if args.max_trial_wall_time_s <= 0.0:
        raise ValueError("--max-trial-wall-time-s must be positive.")
    if args.trial_progress_every <= 0:
        raise ValueError("--trial-progress-every must be positive.")

    schedule = build_schedule(args.suite)
    print_schedule(args, schedule)
    if args.dry_run:
        print("DRY RUN: no model, manifest, or CSV was created.")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    write_or_validate_manifest(args, schedule)
    base_args = campaign.build_base_runner_args(args)
    controller = h1.create_go2_controller(
        repo_path=h1.GO2_RL_GYM_ROOT,
        policy_name=base_args.policy,
        task="mujoco",
        ang_vel_frame=base_args.ang_vel_frame,
    )

    completed = 0
    skipped = 0
    for index, (height, condition) in enumerate(schedule, start=1):
        status = followup.run_cell(
            controller,
            base_args,
            height,
            condition,
            args,
            index,
            len(schedule),
        )
        if status == "completed":
            completed += 1
        else:
            skipped += 1
        condition_id = f"{height.identifier}__{condition.identifier}"
        output_path = os.path.join(args.output_dir, f"{condition_id}.csv")
        stable, total = final_stable_count(output_path)
        print(f"FINAL_STABLE {condition_id}: {stable}/{total}")

    print(
        f"MASS_BOUNDARY_COMPLETE completed={completed} skipped={skipped} "
        f"output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    try:
        main()
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
