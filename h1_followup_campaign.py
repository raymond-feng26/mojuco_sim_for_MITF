"""Targeted H=1 follow-up experiments after the three-height campaign.

The schedule contains three scientifically necessary additions:

1. Matched block/no-block controls at all three platform heights.  Each pair
   uses identical seeds and nuisance sampling; block_enabled is the only
   meaningful difference.
2. Repeat all three block sides at all three heights with 5kg nominal mass and
   new seeds, directly checking whether the surprising size ordering replicates.
3. Add a complete 3 side x 4 mass factorial at the middle height (14.5/29cm),
   separately identifying the size-mass interaction.

No height=5 experiment is included.
"""

import argparse
import contextlib
import csv
import io
import json
import os
import sys
from dataclasses import asdict

import mujoco

import h1_bridge_campaign as campaign
import h1_final_replication_plan as final_plan
import h1_physics_runner as h1


DEFAULT_OUTPUT_DIR = os.path.join(
    os.path.dirname(__file__),
    "diagnostics",
    "h1_v2",
    "followup_campaign_2026-08-05",
)
DEFAULT_SIZE_YAW0_OUTPUT_DIR = os.path.join(
    os.path.dirname(__file__),
    "diagnostics",
    "h1_v2",
    "size_yaw0_seed1000_2026-08-07",
)
MIDDLE_HEIGHT_ID = "u14p5_p29"


def mass_token(mass):
    return f"{mass:.1f}".replace(".", "p")


def size_mass_condition(side, mass):
    return campaign.condition(
        f"size_mass_s{int(round(side * 100)):02d}cm_m{mass_token(mass)}kg",
        "size_mass_factorial",
        block_side=side,
        block_mass=mass,
        block_mass_range=[0.9 * mass, 1.1 * mass],
    )


def no_block_condition():
    return campaign.condition(
        "matched_no_block",
        "matched_control",
        block_enabled=False,
        require_block_use=False,
    )


def all_factorial_conditions():
    return tuple(
        size_mass_condition(side, mass)
        for side in (0.8, 0.6, 0.4)
        for mass in (0.5, 1.0, 2.5, 5.0)
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run targeted H=1 matched controls and size-mass follow-ups."
    )
    parser.add_argument("--xml", default=campaign.DEFAULT_XML)
    parser.add_argument("--policy", default=h1.DEFAULT_POLICY)
    parser.add_argument("--ang-vel-frame", choices=["raw", "local"], default="raw")
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--suite",
        choices=["all", "matched", "size_mass", "size_yaw0"],
        default="all",
    )
    parser.add_argument(
        "--height-case",
        choices=("all",) + tuple(case.identifier for case in campaign.HEIGHT_CASES),
        default="all",
    )
    parser.add_argument("--num-trials", type=int, default=30)
    parser.add_argument(
        "--seed",
        type=int,
        default=1000,
        help="Use new seeds, independent of the original seed 0-29 campaign.",
    )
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


def selected_heights(selector):
    if selector == "all":
        return campaign.HEIGHT_CASES
    return tuple(
        case for case in campaign.HEIGHT_CASES if case.identifier == selector
    )


def build_schedule(args):
    heights = selected_heights(args.height_case)
    factorial = all_factorial_conditions()
    reference = next(
        item
        for item in factorial
        if item.identifier == "size_mass_s80cm_m5p0kg"
    )
    baseline_size_conditions = tuple(
        item for item in factorial if item.identifier.endswith("_m5p0kg")
    )
    no_block = no_block_condition()
    cells = {}

    def add(height_case, sweep_condition):
        condition_id = f"{height_case.identifier}__{sweep_condition.identifier}"
        cells[condition_id] = (height_case, sweep_condition)

    if args.suite in ("all", "matched"):
        for height_case in heights:
            add(height_case, reference)
            add(height_case, no_block)

    if args.suite in ("all", "size_mass"):
        for height_case in heights:
            for sweep_condition in baseline_size_conditions:
                add(height_case, sweep_condition)

        middle = next(
            (case for case in heights if case.identifier == MIDDLE_HEIGHT_ID),
            None,
        )
        if middle is not None:
            for sweep_condition in factorial:
                add(middle, sweep_condition)

    if args.suite == "size_yaw0":
        middle = next(
            (case for case in heights if case.identifier == MIDDLE_HEIGHT_ID),
            None,
        )
        if middle is None:
            raise ValueError("size_yaw0 requires --height-case u14p5_p29 or all.")
        for item in final_plan.build_size_yaw0_schedule():
            add(middle, size_mass_condition(item.block_side_m, item.block_mass_kg))

    schedule = tuple(cells[key] for key in sorted(cells))
    if not schedule:
        raise ValueError("The selected suite/height combination has no cells.")
    return schedule


def unique_conditions(schedule):
    by_id = {}
    for _, sweep_condition in schedule:
        existing = by_id.get(sweep_condition.identifier)
        if existing is not None and existing.overrides != sweep_condition.overrides:
            raise RuntimeError(
                f"Condition identifier has conflicting overrides: {sweep_condition.identifier}"
            )
        by_id[sweep_condition.identifier] = sweep_condition
    return tuple(by_id[key] for key in sorted(by_id))


def write_manifest(output_dir, args, schedule):
    path = os.path.join(output_dir, "campaign_manifest.json")
    heights = {case.identifier: case for case, _ in schedule}
    conditions = unique_conditions(schedule)
    manifest = {
        "experiment": (
            "H=1 seam-safe size replication with block yaw fixed at zero"
            if args.suite == "size_yaw0"
            else "H=1 matched controls and size-mass factorial follow-up"
        ),
        "trials_per_condition": args.num_trials,
        "base_seed": args.seed,
        "height_cases": [asdict(heights[key]) for key in sorted(heights)],
        "mild_nuisance": campaign.MILD_NUISANCE,
        "conditions": [asdict(item) for item in conditions],
        "schedule": [
            {
                "condition_id": f"{height.identifier}__{condition.identifier}",
                "height_case": height.identifier,
                "condition": condition.identifier,
            }
            for height, condition in schedule
        ],
        "design_notes": {
            "matched_controls": "same seeds and nuisance draws; block_enabled differs",
            "size_replication": "3 sides x 3 heights at 5kg with new seeds",
            "size_mass_factorial": "3 sides x 4 masses at u14p5_p29",
            "height_5_included": False,
            "forced_block_yaw_deg": 0.0 if args.suite == "size_yaw0" else None,
        },
    }
    if os.path.exists(path):
        if not args.resume:
            raise FileExistsError(
                f"Manifest already exists: {path}. Use --resume or a new --output-dir."
            )
        return
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")


def print_schedule(args, schedule):
    print("H=1 targeted follow-up campaign")
    print(f"  suite={args.suite}, base_seed={args.seed}")
    print(f"  cells={len(schedule)}, trials_per_cell={args.num_trials}")
    print(f"  total_trials={len(schedule) * args.num_trials}")
    if args.suite == "size_yaw0":
        print("  intervention=force block yaw to 0 deg; all other mild nuisance remains")
    for index, (height, condition) in enumerate(schedule, start=1):
        block_state = "no-block" if not condition.overrides.get("block_enabled", True) else "block"
        print(
            f"  {index:02d}. {height.identifier}__{condition.identifier} "
            f"[{block_state}, family={condition.family}]"
        )


def run_cell(controller, base_args, height, condition, args, index, total):
    condition_id = f"{height.identifier}__{condition.identifier}"
    final_path = os.path.join(args.output_dir, f"{condition_id}.csv")
    partial_path = f"{final_path}.partial"

    if os.path.exists(partial_path):
        if not args.resume:
            raise RuntimeError(
                f"Found incomplete output: {partial_path}. Use --resume to archive it."
            )
        partial_rows = campaign.read_partial_output(
            partial_path, args.num_trials, condition_id
        )
        if len(partial_rows) == args.num_trials:
            if os.path.exists(final_path):
                raise RuntimeError(
                    f"Both final and complete partial outputs exist: {condition_id}"
                )
            os.replace(partial_path, final_path)
            print(f"RECOVER {condition_id}: promoted complete partial")
            return "skipped"
        archive_path, row_count = campaign.archive_partial_output(
            partial_path, args.num_trials, condition_id
        )
        print(
            f"ARCHIVE {condition_id}: retained {row_count}/{args.num_trials} rows "
            f"at {archive_path}; rerunning full cell."
        )

    if os.path.exists(final_path):
        if args.resume and campaign.is_complete_output(
            final_path, args.num_trials, condition_id
        ):
            with open(final_path, newline="") as handle:
                summary = campaign.summary_from_rows(list(csv.DictReader(handle)))
            print(
                f"SKIP {condition_id}: physical={summary['physical']}/{summary['total']} "
                f"continuation={summary['continuation']}/{summary['total']} "
                f"usable={summary['usable']}/{summary['total']}"
            )
            return "skipped"
        raise FileExistsError(
            f"Output exists but is not a matching complete cell: {final_path}"
        )

    condition_args = campaign.configure_condition_args(
        base_args, height, condition, partial_path
    )
    model = mujoco.MjModel.from_xml_path(condition_args.xml)
    data = mujoco.MjData(model)
    h1.configure_scene_geometry(model, data, condition_args)
    print(f"RUN {condition_id} ({index}/{total})")
    progress = campaign.make_trial_progress_callback(
        condition_id, args.trial_progress_every
    )
    if args.show_trial_logs:
        metrics = h1.run_trials(
            controller,
            model,
            data,
            None,
            condition_args,
            progress_callback=progress,
        )
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            metrics = h1.run_trials(
                controller,
                model,
                data,
                None,
                condition_args,
                progress_callback=progress,
            )
    os.replace(partial_path, final_path)
    summary = campaign.summary_from_metrics(metrics)
    failure_text = ", ".join(
        f"{name}={count}" for name, count in summary["failure_modes"].items()
    ) or "none"
    print(
        f"DONE {condition_id}: physical={summary['physical']}/{summary['total']} "
        f"continuation={summary['continuation']}/{summary['total']} "
        f"usable={summary['usable']}/{summary['total']} failures={failure_text}"
    )
    return "completed"


def main():
    args = build_parser().parse_args()
    if args.output_dir is None:
        args.output_dir = (
            DEFAULT_SIZE_YAW0_OUTPUT_DIR
            if args.suite == "size_yaw0"
            else DEFAULT_OUTPUT_DIR
        )
    if args.num_trials <= 0:
        raise ValueError("--num-trials must be positive.")
    if args.max_trial_wall_time_s <= 0.0:
        raise ValueError("--max-trial-wall-time-s must be positive.")
    if args.trial_progress_every <= 0:
        raise ValueError("--trial-progress-every must be positive.")

    schedule = build_schedule(args)
    print_schedule(args, schedule)
    if args.dry_run:
        print("DRY RUN: no model, manifest, or CSV was created.")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    write_manifest(args.output_dir, args, schedule)
    base_args = campaign.build_base_runner_args(args)
    if args.suite == "size_yaw0":
        base_args.forced_block_yaw_deg = 0.0
    controller = h1.create_go2_controller(
        repo_path=h1.GO2_RL_GYM_ROOT,
        policy_name=base_args.policy,
        task="mujoco",
        ang_vel_frame=base_args.ang_vel_frame,
    )

    completed = 0
    skipped = 0
    for index, (height, condition) in enumerate(schedule, start=1):
        status = run_cell(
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
    print(
        f"FOLLOWUP_COMPLETE completed={completed} skipped={skipped} "
        f"output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    try:
        main()
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
