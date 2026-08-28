"""Replay one recorded H=5 0.4 m attribution trial in the MuJoCo viewer.

The formal manifest and CSV files are read-only.  The replay reconstructs the
same one-placement/one-variable draw, runs the frozen sequence, and compares
the replay outcome with the recorded outcome.  It never creates campaign
artifacts or modifies the formal result directory.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

import h5_placement_attribution_04m as campaign
import sequence_h5_reviewer_single_carry_04m as nominal


DEFAULT_RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "diagnostics"
    / "h5_placement_attribution_04m_2026-08-24"
)


class Tee:
    """Mirror Python output to the terminal while retaining it for comparison."""

    def __init__(self, stream):
        self.stream = stream
        self.buffer = io.StringIO()

    def write(self, value):
        self.stream.write(value)
        self.buffer.write(value)
        return len(value)

    def flush(self):
        self.stream.flush()

    def getvalue(self):
        return self.buffer.getvalue()


def build_parser():
    parser = argparse.ArgumentParser(
        description="Replay one recorded H=5 0.4 m attribution trial with a viewer."
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--condition-id", required=True)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--trial-index", type=int)
    selector.add_argument("--trial-seed", type=int)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--show-contacts", action="store_true")
    parser.add_argument("--camera-distance", type=float, default=5.0)
    parser.add_argument(
        "--skip-hash-check",
        action="store_true",
        help="Allow a replay even if a frozen campaign file has changed.",
    )
    return parser


def read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def select_trial_row(results_dir: Path, condition_id: str, trial_index, trial_seed):
    path = results_dir / "trials.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    matches = [row for row in rows if row["condition_id"] == condition_id]
    if trial_index is not None:
        matches = [row for row in matches if int(row["trial_index"]) == trial_index]
        selector = f"trial_index={trial_index}"
    else:
        matches = [row for row in matches if int(row["trial_seed"]) == trial_seed]
        selector = f"trial_seed={trial_seed}"
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one row for {condition_id}, {selector}; found {len(matches)}."
        )
    return path, matches[0]


def condition_from_manifest(manifest, condition_id: str):
    item = next(
        (value for value in manifest.get("conditions", []) if value["identifier"] == condition_id),
        None,
    )
    if item is None:
        raise ValueError(f"Condition is absent from the manifest: {condition_id}")
    return campaign.SweepCondition(
        identifier=item["identifier"],
        family=item["family"],
        lateral_amplitude_m=float(item["lateral_amplitude_m"]),
        gap_amplitude_m=float(item["gap_amplitude_m"]),
        yaw_amplitude_deg=float(item["yaw_amplitude_deg"]),
        trials=int(item["trials"]),
        active_placement=(
            None if item.get("active_placement") is None else int(item["active_placement"])
        ),
        active_variable=item.get("active_variable", "none"),
    )


def resolve_artifact(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return (campaign.REPO_ROOT / path).resolve()


def verify_frozen_artifacts(manifest):
    failures = []
    for name in ("nominal_sequence", "arena_xml", "policy", "runner"):
        record = manifest["artifacts"][name]
        path = resolve_artifact(record["path"])
        if not path.exists():
            failures.append(f"{name}: missing {path}")
            continue
        actual = campaign.sha256_file(path)
        expected = record["sha256"].upper()
        if actual != expected:
            failures.append(f"{name}: expected {expected}, found {actual}")
    if failures:
        raise RuntimeError(
            "Frozen campaign files do not match the formal manifest:\n  "
            + "\n  ".join(failures)
        )


def recorded_placement_rows(results_dir: Path, condition_id: str, trial_index: int):
    path = results_dir / "placements.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["condition_id"] == condition_id
            and int(row["trial_index"]) == trial_index
        ]
    if len(rows) != nominal.HORIZON_PLACEMENTS:
        raise RuntimeError(
            f"Expected {nominal.HORIZON_PLACEMENTS} placement rows; found {len(rows)}."
        )
    return sorted(rows, key=lambda row: int(row["placement_index"]))


def verify_reconstructed_draws(draws, rows):
    for row in rows:
        index = int(row["placement_index"])
        draw = draws[index]
        expected = np.array(
            [float(row["actual_x"]), float(row["actual_y"]), float(row["actual_z"])],
            dtype=float,
        )
        if not np.allclose(draw.actual_pos, expected, atol=1e-12, rtol=0.0):
            raise RuntimeError(
                f"Placement {index} pose does not match the formal ledger: "
                f"reconstructed={draw.actual_pos.tolist()}, recorded={expected.tolist()}"
            )
        if not math.isclose(
            draw.yaw_error_deg,
            float(row["yaw_error_deg"]),
            abs_tol=1e-12,
            rel_tol=0.0,
        ):
            raise RuntimeError(f"Placement {index} yaw does not match the formal ledger.")


def as_bool(value: str) -> bool:
    return value.strip().lower() == "true"


def print_recorded_trial(source_path: Path, row, placement_rows):
    print("Recorded formal trial")
    print(f"  source={source_path}")
    print(
        f"  condition={row['condition_id']} trial_index={row['trial_index']} "
        f"trial_seed={row['trial_seed']}"
    )
    print(
        f"  expected sequence_success={row['sequence_success']} "
        f"failure_phase={row['failure_phase'] or 'none'}"
    )
    print(
        f"  expected placements={row['placements_completed']}/5 "
        f"sim_time={float(row['sim_time_s']):.3f}s"
    )
    active = [item for item in placement_rows if as_bool(item["noise_active"])]
    if not active:
        print("  tested placement error=none (exact nominal control)")
    else:
        item = active[0]
        print(
            f"  tested=P{item['placement_index']} {item['active_variable']} "
            f"lateral={100.0 * float(item['lateral_error_m']):+.3f}cm "
            f"gap={100.0 * float(item['gap_m']):.3f}cm "
            f"yaw={float(item['yaw_error_deg']):+.3f}deg"
        )
        print(
            "  actual placement pose=("
            f"{float(item['actual_x']):.4f}, {float(item['actual_y']):.4f}, "
            f"{float(item['actual_z']):.4f})"
        )


def build_runtime(manifest, condition, trial_index):
    fixed = manifest["fixed_runtime"]
    policy = fixed["policy"]
    cfg, resolved_profile = nominal.select_sequence_config(nominal.CFG, policy, "robotlab")
    if resolved_profile != "robotlab":
        raise RuntimeError("The replay requires the frozen robotlab profile.")

    policy_path = campaign.resolve_policy_path(policy)
    arena_path = resolve_artifact(manifest["artifacts"]["arena_xml"]["path"])
    controller = nominal.create_go2_controller(
        repo_path=nominal.GO2_RL_GYM_ROOT,
        policy_name=policy,
        task="mujoco",
        ang_vel_frame=fixed["ang_vel_frame"],
    )
    model = mujoco.MjModel.from_xml_path(str(arena_path))
    if not np.isclose(model.opt.timestep, nominal.SIM_DT):
        raise RuntimeError(f"Model timestep {model.opt.timestep} != {nominal.SIM_DT}.")
    if fixed["friction_scope"] == "global":
        nominal.set_global_sliding_friction(model, float(fixed["friction"]))
    else:
        nominal.set_arena_sliding_friction(model, float(fixed["friction"]))
    data = campaign.initialize_trial_data(model, controller, float(fixed["start_y"]))
    base_seed = int(manifest["base_seed"])
    trial_seed = base_seed + trial_index
    draws = campaign.sample_placement_plan(condition, base_seed, trial_index)
    runtime = campaign.PlacementRuntime(
        draws, condition.identifier, trial_index, trial_seed
    )
    return controller, model, data, cfg, draws, runtime, policy_path


def run_replay(controller, model, data, cfg, runtime, viewer):
    tee = Tee(sys.stdout)
    with runtime, contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
        success = bool(nominal.run_sequence(controller, model, data, viewer, cfg))
    log_text = tee.getvalue()
    phase = "" if success else campaign.last_phase_from_log(log_text)
    reason = campaign.failure_reason_from_log(log_text, success)
    return success, phase, reason


def print_comparison(row, success, phase, reason, runtime, data):
    recorded_success = as_bool(row["sequence_success"])
    recorded_phase = row["failure_phase"]
    outcome_match = recorded_success == success
    phase_match = recorded_success or recorded_phase == phase
    print("\nREPLAY COMPARISON")
    print(
        f"  recorded={'SUCCESS' if recorded_success else 'FAILURE'} "
        f"phase={recorded_phase or 'complete'}"
    )
    print(
        f"  replay={'SUCCESS' if success else 'FAILURE'} "
        f"phase={phase or 'complete'}"
    )
    print(f"  replay_reason={reason or 'none'}")
    print(f"  placements={runtime.run_state.placements}/5 carry={runtime.run_state.carried_body or 'EMPTY'}")
    print(
        f"  final_base=({data.qpos[0]:.3f}, {data.qpos[1]:.3f}, {data.qpos[2]:.3f}) "
        f"sim_time={data.time:.3f}s"
    )
    print(f"  outcome_match={outcome_match} phase_match={phase_match}")
    return outcome_match and phase_match


def main():
    args = build_parser().parse_args()
    if args.camera_distance <= 0.0:
        raise ValueError("--camera-distance must be positive.")
    results_dir = args.results_dir.resolve()
    manifest = read_json(results_dir / "campaign_manifest.json")
    if not args.skip_hash_check:
        verify_frozen_artifacts(manifest)
    source_path, row = select_trial_row(
        results_dir,
        args.condition_id,
        args.trial_index,
        args.trial_seed,
    )
    trial_index = int(row["trial_index"])
    condition = condition_from_manifest(manifest, args.condition_id)
    placement_rows = recorded_placement_rows(results_dir, args.condition_id, trial_index)
    controller, model, data, cfg, draws, runtime, _ = build_runtime(
        manifest, condition, trial_index
    )
    verify_reconstructed_draws(draws, placement_rows)
    print_recorded_trial(source_path, row, placement_rows)
    print("  formal files and reconstructed placement ledger: verified")

    if args.no_viewer:
        success, phase, reason = run_replay(
            controller, model, data, cfg, runtime, None
        )
        if not print_comparison(row, success, phase, reason, runtime, data):
            raise RuntimeError("Replay outcome did not match the formal record.")
        return

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = 1
        viewer.cam.distance = args.camera_distance
        if args.show_contacts:
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        time.sleep(nominal.SOURCE_PREVIEW_SECONDS)
        success, phase, reason = run_replay(
            controller, model, data, cfg, runtime, viewer
        )
        matched = print_comparison(row, success, phase, reason, runtime, data)
        print("Viewer left open with physics paused at the final state.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)
    if not matched:
        raise RuntimeError("Replay outcome did not match the formal record.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
