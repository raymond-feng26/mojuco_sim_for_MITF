"""Run the targeted H=1 contact-validity audit.

This script never edits the source campaign CSVs. It replays seven recorded
trials under three isolated interventions and writes a new 21-row table with
the contact diagnostics added by ``h1_physics_runner.py``.
"""

import argparse
import contextlib
import csv
import io
import json
import os
import sys
from dataclasses import asdict
from types import SimpleNamespace

import mujoco

import h1_bridge_campaign as campaign
import h1_contact_audit_plan as audit_plan
import h1_physics_runner as h1
import h1_replay_campaign_trial as replay


REPO_ROOT = os.path.dirname(__file__)
DEFAULT_OUTPUT_DIR = os.path.join(
    REPO_ROOT,
    "diagnostics",
    "h1_v2",
    "contact_audit_2026-08-07",
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Replay the 21-run H=1 contact-validity audit matrix."
    )
    parser.add_argument("--xml", default=campaign.DEFAULT_XML)
    parser.add_argument("--policy", default=h1.DEFAULT_POLICY)
    parser.add_argument("--ang-vel-frame", choices=["raw", "local"], default="raw")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-trial-wall-time-s", type=float, default=300.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show-trial-logs", action="store_true")
    return parser


def audit_key(case, variant):
    return f"{case.identifier}__{variant.identifier}"


def final_stable_success(metric):
    return bool(
        metric.continuation_success
        and not metric.block_final_shifted
        and not metric.block_final_tipped
    )


def print_schedule(schedule):
    print("H=1 contact-validity audit")
    print(f"  cases={len(audit_plan.AUDIT_CASES)}, variants={len(audit_plan.AUDIT_VARIANTS)}")
    print(f"  total_runs={len(schedule)}")
    for index, (case, variant) in enumerate(schedule, start=1):
        print(
            f"  {index:02d}. {audit_key(case, variant)} "
            f"[{case.condition_id}, seed={case.seed}]"
        )


def expected_manifest():
    return {
        "experiment": "H=1 contact-validity audit",
        "source_campaigns_are_read_only": True,
        "cases": [asdict(item) for item in audit_plan.AUDIT_CASES],
        "variants": [asdict(item) for item in audit_plan.AUDIT_VARIANTS],
        "interpretation": {
            "yaw0": "isolates the yaw-created block/platform seam wedge",
            "dt1ms": "isolates timestep sensitivity while preserving geometry",
            "primary_success": "continuation success with final block shift <=5cm and final tilt <=10deg",
        },
    }


def write_or_validate_manifest(output_dir, resume):
    path = os.path.join(output_dir, "audit_manifest.json")
    expected = expected_manifest()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != expected:
            raise RuntimeError(f"Existing audit manifest does not match this plan: {path}")
        if not resume:
            raise FileExistsError(f"Audit manifest already exists: {path}. Use --resume.")
        return
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(expected, handle, indent=2)
        handle.write("\n")


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def append_row(path, row):
    exists = os.path.exists(path)
    fieldnames = list(row)
    if exists:
        with open(path, newline="") as handle:
            existing_fields = csv.DictReader(handle).fieldnames
        if existing_fields != fieldnames:
            raise RuntimeError(f"Partial audit CSV schema mismatch: {path}")
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def replay_cli_args(args, results_dir, case, variant):
    return SimpleNamespace(
        results_dir=results_dir,
        condition_id=case.condition_id,
        seed=case.seed,
        trial_index=None,
        xml=args.xml,
        policy=args.policy,
        ang_vel_frame=args.ang_vel_frame,
        verbose_every=0.0,
        max_trial_wall_time_s=args.max_trial_wall_time_s,
        no_viewer=True,
        csv=None,
        force_block_yaw_deg=variant.forced_block_yaw_deg,
        timestep=variant.timestep_s,
        solver_iterations=None,
        show_contacts=False,
    )


def run_one(controller, args, case, variant):
    results_dir = os.path.join(REPO_ROOT, case.results_dir)
    manifest = replay.load_manifest(results_dir)
    source_path, source_row = replay.select_source_row(
        results_dir,
        case.condition_id,
        case.seed,
        None,
    )
    height_case, sweep_condition = replay.condition_from_manifest(
        manifest,
        case.condition_id,
    )
    cli_args = replay_cli_args(args, results_dir, case, variant)
    replay_args = replay.build_replay_args(
        cli_args,
        manifest,
        height_case,
        sweep_condition,
        source_row,
    )

    model = mujoco.MjModel.from_xml_path(replay_args.xml)
    replay.apply_model_overrides(model, cli_args)
    data = mujoco.MjData(model)
    h1.configure_scene_geometry(model, data, replay_args)
    original_control_decimation = int(controller.control_decimation)
    applied_control_decimation = variant.control_decimation or original_control_decimation
    controller.control_decimation = applied_control_decimation
    controller.reset()
    trial_index = int(source_row["trial_index"]) - 1
    if args.show_trial_logs:
        metric = h1.run_trial(
            controller,
            model,
            data,
            None,
            replay_args,
            trial_index,
        )
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            metric = h1.run_trial(
                controller,
                model,
                data,
                None,
                replay_args,
                trial_index,
            )
    controller.control_decimation = original_control_decimation

    return {
        "audit_key": audit_key(case, variant),
        "audit_case": case.identifier,
        "audit_variant": variant.identifier,
        "source_csv": os.path.relpath(source_path, REPO_ROOT),
        "source_condition_id": case.condition_id,
        "source_seed": case.seed,
        "source_outcome": source_row["outcome"],
        "source_failure_mode": source_row["failure_mode"],
        "source_success_platform": source_row["success_platform"],
        "source_continuation_success": source_row.get("continuation_success", ""),
        "forced_block_yaw_deg": (
            "" if variant.forced_block_yaw_deg is None else variant.forced_block_yaw_deg
        ),
        "model_timestep_s": float(model.opt.timestep),
        "model_solver_iterations": int(model.opt.iterations),
        "model_noslip_iterations": int(model.opt.noslip_iterations),
        "final_stable_success": final_stable_success(metric),
        **asdict(metric),
    }


def validate_completed_rows(rows, expected_keys):
    keys = [row.get("audit_key") for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Audit CSV contains duplicate audit_key values.")
    unexpected = set(keys) - expected_keys
    if unexpected:
        raise RuntimeError(f"Audit CSV contains unexpected keys: {sorted(unexpected)}")


def main():
    args = build_parser().parse_args()
    if args.max_trial_wall_time_s <= 0.0:
        raise ValueError("--max-trial-wall-time-s must be positive.")
    schedule = audit_plan.build_audit_schedule()
    print_schedule(schedule)
    if args.dry_run:
        print("DRY RUN: no model, manifest, or CSV was created.")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    final_path = os.path.join(args.output_dir, "contact_audit.csv")
    partial_path = f"{final_path}.partial"
    expected_keys = {audit_key(case, variant) for case, variant in schedule}

    if os.path.exists(final_path):
        rows = read_rows(final_path)
        validate_completed_rows(rows, expected_keys)
        if args.resume and {row["audit_key"] for row in rows} == expected_keys:
            print(f"AUDIT_COMPLETE existing_rows={len(rows)} output={final_path}")
            return
        raise FileExistsError(f"Audit output already exists: {final_path}")

    if os.path.exists(partial_path) and not args.resume:
        raise RuntimeError(f"Found incomplete audit output: {partial_path}. Use --resume.")

    write_or_validate_manifest(args.output_dir, args.resume)
    existing_rows = read_rows(partial_path)
    validate_completed_rows(existing_rows, expected_keys)
    completed_keys = {row["audit_key"] for row in existing_rows}

    controller = h1.create_go2_controller(
        repo_path=h1.GO2_RL_GYM_ROOT,
        policy_name=args.policy,
        task="mujoco",
        ang_vel_frame=args.ang_vel_frame,
    )
    for index, (case, variant) in enumerate(schedule, start=1):
        key = audit_key(case, variant)
        if key in completed_keys:
            print(f"SKIP {key} ({index}/{len(schedule)})")
            continue
        print(f"RUN {key} ({index}/{len(schedule)})")
        row = run_one(controller, args, case, variant)
        append_row(partial_path, row)
        print(
            f"DONE {key}: {row['outcome']}/{row['failure_mode']} "
            f"physical={row['success_platform']} continuation={row['continuation_success']} "
            f"final_stable={row['final_stable_success']}"
        )

    rows = read_rows(partial_path)
    validate_completed_rows(rows, expected_keys)
    if {row["audit_key"] for row in rows} != expected_keys:
        raise RuntimeError("Audit ended without all planned rows.")
    os.replace(partial_path, final_path)
    print(f"AUDIT_COMPLETE rows={len(rows)} output={final_path}")


if __name__ == "__main__":
    try:
        main()
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
