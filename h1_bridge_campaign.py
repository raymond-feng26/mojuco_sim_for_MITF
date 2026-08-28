"""Reproducible three-height H=1 bridge robustness campaign.

Each condition runs a movable block followed by a higher fixed platform.  The
legacy H=1 perturbation families are retained (friction, mass, constrained XY
placement, block yaw, and approach yaw), while block side length and small-
mass block conditions are added.  Every family keeps the other nuisance
variables active, so the reported rates are not optimistic one-factor-only
rates.
"""

import argparse
import contextlib
import copy
import csv
import io
import json
import os
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime

import mujoco

import h1_physics_runner as h1


DEFAULT_XML = os.path.join(
    h1.GO2_RL_GYM_ROOT, "resources", "robots", "go2", "h1_step_bridge.xml"
)
DEFAULT_OUTPUT_DIR = os.path.join(
    os.path.dirname(__file__), "diagnostics", "h1_v2", "bridge_campaign"
)


@dataclass(frozen=True)
class HeightCase:
    identifier: str
    block_height_m: float
    platform_top_z_m: float


@dataclass(frozen=True)
class SweepCondition:
    identifier: str
    family: str
    overrides: dict


HEIGHT_CASES = (
    HeightCase("u13p5_p27", 0.135, 0.270),
    HeightCase("u14p5_p29", 0.145, 0.290),
    HeightCase("u15_p30", 0.150, 0.300),
)

# These remain active unless the corresponding family is being swept.  They
# deliberately make the one-factor sweeps more realistic than an idealized,
# otherwise perfect scene.
MILD_NUISANCE = {
    "friction_range": [0.75, 0.85],
    "block_mass": 5.0,
    "block_mass_range": [4.5, 5.5],
    "block_side": 0.8,
    "noise_xy": 0.02,
    "noise_yaw_deg": 5.0,
    "approach_yaw_noise_deg": 3.0,
    "balanced_approach_yaw": False,
}


def condition(identifier, family, **overrides):
    values = dict(MILD_NUISANCE)
    values.update(overrides)
    return SweepCondition(identifier, family, values)


def all_conditions():
    conditions = [condition("joint_mild", "baseline")]

    for center in (0.20, 0.40, 0.60, 0.80, 1.00, 1.20):
        conditions.append(
            condition(
                f"friction_{int(round(center * 100)):03d}",
                "friction",
                friction_range=[center - 0.05, center + 0.05],
            )
        )

    for mass in (0.5, 1.0, 2.5, 5.0, 7.5):
        conditions.append(
            condition(
                f"mass_{str(mass).replace('.', 'p')}kg",
                "mass",
                block_mass=mass,
                block_mass_range=[0.9 * mass, 1.1 * mass],
            )
        )

    for side in (0.8, 0.6, 0.4):
        conditions.append(
            condition(
                f"side_{int(round(side * 100)):02d}cm",
                "block_side",
                block_side=side,
            )
        )

    for amplitude_cm in (2, 5, 8, 10):
        conditions.append(
            condition(
                f"placement_{amplitude_cm:02d}cm",
                "placement_xy",
                noise_xy=amplitude_cm / 100.0,
            )
        )

    for amplitude_deg in (5, 10, 15, 20):
        conditions.append(
            condition(
                f"block_yaw_{amplitude_deg:02d}deg",
                "block_yaw",
                noise_yaw_deg=float(amplitude_deg),
            )
        )

    for amplitude_deg in (5, 10):
        conditions.append(
            condition(
                f"approach_yaw_{amplitude_deg:02d}deg_balanced",
                "approach_yaw",
                approach_yaw_noise_deg=float(amplitude_deg),
                balanced_approach_yaw=True,
            )
        )

    # These are the requested light-and-small interaction cases.  Each still
    # includes mild friction, placement, block-yaw, and approach-yaw noise.
    for side in (0.8, 0.6, 0.4):
        conditions.append(
            condition(
                f"small_light_side_{int(round(side * 100)):02d}cm_mass_0p5kg",
                "small_light",
                block_side=side,
                block_mass=0.5,
                block_mass_range=[0.45, 0.55],
            )
        )

    return tuple(conditions)


SUITE_FAMILIES = {
    "all": None,
    "baseline": {"baseline"},
    "legacy": {
        "baseline",
        "friction",
        "mass",
        "placement_xy",
        "block_yaw",
        "approach_yaw",
    },
    "geometry": {"baseline", "block_side", "small_light"},
}


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run the H=1-v2 bridge robustness campaign across three heights."
    )
    parser.add_argument("--xml", default=DEFAULT_XML)
    parser.add_argument("--policy", default=h1.DEFAULT_POLICY)
    parser.add_argument("--ang-vel-frame", choices=["raw", "local"], default="raw")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--suite", choices=tuple(SUITE_FAMILIES), default="all")
    parser.add_argument(
        "--height-case",
        choices=("all",) + tuple(case.identifier for case in HEIGHT_CASES),
        default="all",
    )
    parser.add_argument("--num-trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration", type=float, default=7.0)
    parser.add_argument(
        "--max-trial-wall-time-s",
        type=float,
        default=60.0,
        help=(
            "Per-trial wall-clock watchdog. A timed-out trial is recorded as "
            "wall_time_timeout so the campaign can continue."
        ),
    )
    parser.add_argument("--speed", type=float, default=0.9)
    parser.add_argument("--hold-time", type=float, default=0.35)
    parser.add_argument("--target-yaw-deg", type=float, default=90.0)
    parser.add_argument("--success-yaw-limit-deg", type=float, default=20.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show-trial-logs", action="store_true")
    parser.add_argument(
        "--trial-progress-every",
        type=int,
        default=1,
        help="Print a heartbeat before every Nth trial (default: 1).",
    )
    return parser


def select_cases(selector):
    if selector == "all":
        return HEIGHT_CASES
    return tuple(case for case in HEIGHT_CASES if case.identifier == selector)


def select_conditions(suite):
    families = SUITE_FAMILIES[suite]
    conditions = all_conditions()
    if families is None:
        return conditions
    return tuple(item for item in conditions if item.family in families)


def build_base_runner_args(args):
    runner_args = h1.build_parser().parse_args([])
    runner_args.xml = args.xml
    runner_args.policy = args.policy
    runner_args.ang_vel_frame = args.ang_vel_frame
    runner_args.no_viewer = True
    runner_args.goal = "platform"
    runner_args.block_enabled = True
    runner_args.require_block_use = True
    runner_args.min_block_contact_legs = 2
    runner_args.num_trials = args.num_trials
    runner_args.seed = args.seed
    runner_args.duration = args.duration
    runner_args.max_trial_wall_time_s = args.max_trial_wall_time_s
    runner_args.speed = args.speed
    runner_args.hold_time = args.hold_time
    runner_args.target_yaw_deg = args.target_yaw_deg
    runner_args.success_yaw_limit_deg = args.success_yaw_limit_deg
    runner_args.verbose_every = 0.0
    return runner_args


def configure_condition_args(base_args, height_case, sweep_condition, output_path):
    condition_args = copy.copy(base_args)
    for name, value in sweep_condition.overrides.items():
        setattr(condition_args, name, copy.deepcopy(value))

    condition_args.block_height = height_case.block_height_m
    condition_args.platform_top_z = height_case.platform_top_z_m
    condition_args.block_x = 0.0
    # A zero-gap, unrotated block is flush to the platform.  The runner then
    # adjusts the centre correctly for the sampled yaw and placement gap.
    condition_args.block_y = h1.PLATFORM_FRONT_Y - condition_args.block_side / 2.0
    condition_args.condition_id = f"{height_case.identifier}__{sweep_condition.identifier}"
    condition_args.csv = output_path
    h1.validate_args(condition_args)
    return condition_args


def bool_value(value):
    return str(value).strip().lower() == "true"


def continuation_from_row(row):
    raw_value = row.get("continuation_success")
    if raw_value is not None and str(raw_value).strip():
        return bool_value(raw_value)
    required = (
        "success_platform",
        "yaw_ok",
        "edge_ok",
        "final_attitude_ok",
        "full_support_ok",
        "bridge_used",
    )
    return all(bool_value(row.get(name, False)) for name in required)


def summary_from_rows(rows):
    total = len(rows)
    physical = sum(bool_value(row["success_platform"]) for row in rows)
    continuation = sum(continuation_from_row(row) for row in rows)
    usable = sum(bool_value(row["usable_success"]) for row in rows)
    bridge_used = sum(bool_value(row["bridge_used"]) for row in rows)
    failures = Counter(
        row["failure_mode"] for row in rows if not bool_value(row["usable_success"])
    )
    return {
        "total": total,
        "physical": physical,
        "continuation": continuation,
        "usable": usable,
        "bridge_used": bridge_used,
        "failure_modes": dict(sorted(failures.items())),
    }


def summary_from_metrics(metrics):
    return {
        "total": len(metrics),
        "physical": sum(metric.success_platform for metric in metrics),
        "continuation": sum(metric.continuation_success for metric in metrics),
        "usable": sum(metric.usable_success for metric in metrics),
        "bridge_used": sum(metric.bridge_used for metric in metrics),
        "failure_modes": dict(
            sorted(
                Counter(
                    metric.failure_mode for metric in metrics if not metric.usable_success
                ).items()
            )
        ),
    }


def is_complete_output(path, expected_trials, condition_id):
    if not os.path.exists(path):
        return False
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != expected_trials:
        return False
    return all(row.get("condition_id") == condition_id for row in rows)


def read_partial_output(path, expected_trials, condition_id):
    """Validate and return an interrupted condition's already-written rows."""
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "condition_id" not in reader.fieldnames:
            raise RuntimeError(f"Incomplete output has no condition_id column: {path}")
        rows = list(reader)
    if len(rows) > expected_trials:
        raise RuntimeError(
            f"Incomplete output has {len(rows)} rows, more than the requested "
            f"{expected_trials}: {path}"
        )
    if not all(row.get("condition_id") == condition_id for row in rows):
        raise RuntimeError(
            f"Incomplete output has a different condition_id than {condition_id}: {path}"
        )
    return rows


def archive_partial_output(path, expected_trials, condition_id):
    """Keep interrupted data outside the final-results set, then restart cleanly."""
    rows = read_partial_output(path, expected_trials, condition_id)
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    archive_path = f"{path}.interrupted_{timestamp}"
    suffix = 1
    while os.path.exists(archive_path):
        archive_path = f"{path}.interrupted_{timestamp}_{suffix}"
        suffix += 1
    os.replace(path, archive_path)
    return archive_path, len(rows)


def make_trial_progress_callback(condition_id, every):
    """Print progress even when detailed runner output is captured."""
    def report(event, trial_index, total_trials, seed, metric):
        if event != "start":
            return
        if (trial_index - 1) % every != 0 and trial_index != total_trials:
            return
        print(
            f"  TRIAL {condition_id} {trial_index}/{total_trials} seed={seed}",
            file=sys.__stdout__,
            flush=True,
        )

    return report


def write_manifest(output_dir, args, cases, conditions):
    path = os.path.join(output_dir, "campaign_manifest.json")
    manifest = {
        "experiment": "H=1-v2 three-height bridge robustness campaign",
        "trials_per_condition": args.num_trials,
        "base_seed": args.seed,
        "height_cases": [asdict(case) for case in cases],
        "mild_nuisance": MILD_NUISANCE,
        "conditions": [asdict(item) for item in conditions],
        "require_block_use": True,
        "min_block_contact_legs": 2,
    }
    if os.path.exists(path) and not args.resume:
        raise FileExistsError(
            f"Manifest already exists: {path}. Use --resume or a new --output-dir."
        )
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")


def print_schedule(cases, conditions, trials):
    print("H=1-v2 bridge campaign")
    print("  height cases:")
    for case in cases:
        print(
            f"    {case.identifier}: block={case.block_height_m * 100:.1f}cm, "
            f"platform={case.platform_top_z_m * 100:.1f}cm"
        )
    print(f"  conditions per height: {len(conditions)}")
    print(f"  output files: {len(cases) * len(conditions)}")
    print(f"  total trials: {len(cases) * len(conditions) * trials}")
    print("  all conditions retain mild background friction, mass, XY, block-yaw, and approach-yaw perturbations unless that family is being swept.")


def main():
    args = build_parser().parse_args()
    if args.num_trials <= 0:
        raise ValueError("--num-trials must be positive.")
    if args.num_trials % 2 != 0:
        raise ValueError("--num-trials must be even because approach-yaw conditions use paired signs.")
    if args.max_trial_wall_time_s <= 0.0:
        raise ValueError("--max-trial-wall-time-s must be positive.")
    if args.trial_progress_every <= 0:
        raise ValueError("--trial-progress-every must be positive.")

    cases = select_cases(args.height_case)
    conditions = select_conditions(args.suite)
    print_schedule(cases, conditions, args.num_trials)
    if args.dry_run:
        print("DRY RUN: no model, CSV, or manifest was created.")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    write_manifest(args.output_dir, args, cases, conditions)
    base_args = build_base_runner_args(args)
    controller = h1.create_go2_controller(
        repo_path=h1.GO2_RL_GYM_ROOT,
        policy_name=base_args.policy,
        task="mujoco",
        ang_vel_frame=base_args.ang_vel_frame,
    )

    completed = 0
    skipped = 0
    for height_case in cases:
        for sweep_condition in conditions:
            condition_id = f"{height_case.identifier}__{sweep_condition.identifier}"
            final_path = os.path.join(args.output_dir, f"{condition_id}.csv")
            partial_path = f"{final_path}.partial"
            if os.path.exists(partial_path):
                if not args.resume:
                    raise RuntimeError(
                        f"Found incomplete output: {partial_path}. Use --resume to archive it "
                        "and rerun this condition, or inspect it manually first."
                    )
                partial_rows = read_partial_output(
                    partial_path, args.num_trials, condition_id
                )
                if len(partial_rows) == args.num_trials:
                    if os.path.exists(final_path):
                        raise RuntimeError(
                            f"Both final and complete partial outputs exist for {condition_id}; "
                            "inspect them manually."
                        )
                    os.replace(partial_path, final_path)
                    summary = summary_from_rows(partial_rows)
                    print(
                        f"RECOVER {condition_id}: promoted complete partial "
                        f"physical={summary['physical']}/{summary['total']} "
                        f"usable={summary['usable']}/{summary['total']}"
                    )
                    skipped += 1
                    continue
                archive_path, row_count = archive_partial_output(
                    partial_path, args.num_trials, condition_id
                )
                print(
                    f"ARCHIVE {condition_id}: retained interrupted {row_count}/"
                    f"{args.num_trials} rows at {archive_path}; rerunning the full condition."
                )
            if os.path.exists(final_path):
                if args.resume and is_complete_output(final_path, args.num_trials, condition_id):
                    with open(final_path, newline="") as handle:
                        summary = summary_from_rows(list(csv.DictReader(handle)))
                    print(
                        f"SKIP {condition_id}: physical={summary['physical']}/{summary['total']} "
                        f"usable={summary['usable']}/{summary['total']}"
                    )
                    skipped += 1
                    continue
                raise FileExistsError(
                    f"Output already exists and is not a matching completed run: {final_path}"
                )

            condition_args = configure_condition_args(
                base_args, height_case, sweep_condition, partial_path
            )
            model = mujoco.MjModel.from_xml_path(condition_args.xml)
            data = mujoco.MjData(model)
            h1.configure_scene_geometry(model, data, condition_args)

            print(
                f"RUN {condition_id} ({completed + skipped + 1}/"
                f"{len(cases) * len(conditions)})"
            )
            progress_callback = make_trial_progress_callback(
                condition_id, args.trial_progress_every
            )
            if args.show_trial_logs:
                metrics = h1.run_trials(
                    controller,
                    model,
                    data,
                    None,
                    condition_args,
                    progress_callback=progress_callback,
                )
            else:
                with contextlib.redirect_stdout(io.StringIO()):
                    metrics = h1.run_trials(
                        controller,
                        model,
                        data,
                        None,
                        condition_args,
                        progress_callback=progress_callback,
                    )
            os.replace(partial_path, final_path)
            summary = summary_from_metrics(metrics)
            failure_text = ", ".join(
                f"{name}={count}" for name, count in summary["failure_modes"].items()
            ) or "none"
            print(
                f"DONE {condition_id}: physical={summary['physical']}/{summary['total']} "
                f"usable={summary['usable']}/{summary['total']} "
                f"bridge_used={summary['bridge_used']}/{summary['total']} "
                f"failures={failure_text}"
            )
            completed += 1

    print(
        f"CAMPAIGN_COMPLETE completed={completed} skipped={skipped} "
        f"output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileExistsError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)