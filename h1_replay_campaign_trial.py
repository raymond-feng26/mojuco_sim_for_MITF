"""Replay one recorded H=1 campaign trial with an optional MuJoCo viewer.

The campaign manifest reconstructs the condition, while the selected CSV row
provides the exact seed and approach-yaw sample (including paired/balanced yaw
conditions).  The source CSV is never modified.
"""

import argparse
import csv
import json
import os
import sys
import time

import mujoco
import mujoco.viewer

import h1_bridge_campaign as campaign
from h1_contact_diagnostics import preserved_control_decimation
import h1_physics_runner as h1


DEFAULT_RESULTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "diagnostics",
    "h1_v2",
    "bridge_campaign_2026-08-04",
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Replay one recorded H=1 campaign row with the MuJoCo viewer."
    )
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--condition-id", required=True)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--seed", type=int)
    selector.add_argument("--trial-index", type=int)
    parser.add_argument("--xml", default=campaign.DEFAULT_XML)
    parser.add_argument("--policy", default=h1.DEFAULT_POLICY)
    parser.add_argument("--ang-vel-frame", choices=["raw", "local"], default="raw")
    parser.add_argument("--verbose-every", type=float, default=0.25)
    parser.add_argument("--max-trial-wall-time-s", type=float, default=300.0)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument(
        "--force-block-yaw-deg",
        type=float,
        default=None,
        help="Force the final block yaw while preserving all other sampled nuisances.",
    )
    parser.add_argument(
        "--timestep",
        type=float,
        default=None,
        help="Optional MuJoCo timestep override in seconds.",
    )
    parser.add_argument(
        "--solver-iterations",
        type=int,
        default=None,
        help="Optional MuJoCo solver iteration override.",
    )
    parser.add_argument(
        "--control-decimation",
        type=int,
        default=None,
        help="Optional controller decimation; otherwise timestep changes preserve the policy rate.",
    )
    parser.add_argument(
        "--show-contacts",
        action="store_true",
        help="Show MuJoCo contact points and contact forces in the viewer.",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional new CSV for the replay result; the source campaign CSV is read-only.",
    )
    return parser


def load_manifest(results_dir):
    path = os.path.join(results_dir, "campaign_manifest.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Campaign manifest not found: {path}")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def select_source_row(results_dir, condition_id, seed, trial_index):
    path = os.path.join(results_dir, f"{condition_id}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Condition CSV not found: {path}")
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if seed is not None:
        matches = [row for row in rows if int(row["seed"]) == seed]
        selector = f"seed={seed}"
    else:
        matches = [row for row in rows if int(row["trial_index"]) == trial_index]
        selector = f"trial_index={trial_index}"
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one row for {condition_id}, {selector}; found {len(matches)}."
        )
    return path, matches[0]


def condition_from_manifest(manifest, condition_id):
    try:
        height_id, condition_name = condition_id.split("__", 1)
    except ValueError as error:
        raise ValueError(
            "--condition-id must look like u13p5_p27__friction_020."
        ) from error

    height_data = next(
        (item for item in manifest["height_cases"] if item["identifier"] == height_id),
        None,
    )
    condition_data = next(
        (item for item in manifest["conditions"] if item["identifier"] == condition_name),
        None,
    )
    if height_data is None:
        raise ValueError(f"Height case is absent from manifest: {height_id}")
    if condition_data is None:
        raise ValueError(f"Condition is absent from manifest: {condition_name}")

    height_case = campaign.HeightCase(
        height_data["identifier"],
        float(height_data["block_height_m"]),
        float(height_data["platform_top_z_m"]),
    )
    sweep_condition = campaign.SweepCondition(
        condition_data["identifier"],
        condition_data["family"],
        condition_data["overrides"],
    )
    return height_case, sweep_condition


def build_replay_args(cli_args, manifest, height_case, sweep_condition, row):
    campaign_args = campaign.build_parser().parse_args([])
    campaign_args.xml = cli_args.xml
    campaign_args.policy = cli_args.policy
    campaign_args.ang_vel_frame = cli_args.ang_vel_frame
    campaign_args.num_trials = int(manifest.get("trials_per_condition", 30))
    campaign_args.seed = int(manifest.get("base_seed", 0))
    campaign_args.max_trial_wall_time_s = cli_args.max_trial_wall_time_s
    base_args = campaign.build_base_runner_args(campaign_args)
    replay_args = campaign.configure_condition_args(
        base_args,
        height_case,
        sweep_condition,
        cli_args.csv,
    )

    replay_args.num_trials = 1
    replay_args.seed = int(row["seed"])
    replay_args.no_viewer = cli_args.no_viewer
    replay_args.verbose_every = cli_args.verbose_every
    replay_args.max_trial_wall_time_s = cli_args.max_trial_wall_time_s
    replay_args.csv = cli_args.csv
    replay_args.balanced_approach_yaw = False
    replay_args.forced_approach_yaw_noise_deg = float(
        row["approach_yaw_noise_sample_deg"]
    )
    replay_args.forced_block_yaw_deg = cli_args.force_block_yaw_deg
    h1.validate_args(replay_args)
    return replay_args


def apply_model_overrides(model, cli_args):
    original_timestep_s = float(model.opt.timestep)
    if cli_args.timestep is not None:
        if cli_args.timestep <= 0.0:
            raise ValueError("--timestep must be positive.")
        model.opt.timestep = float(cli_args.timestep)
    if cli_args.solver_iterations is not None:
        if cli_args.solver_iterations <= 0:
            raise ValueError("--solver-iterations must be positive.")
        model.opt.iterations = int(cli_args.solver_iterations)
    return original_timestep_s


def apply_controller_overrides(controller, cli_args, original_timestep_s, applied_timestep_s):
    if cli_args.control_decimation is not None:
        if cli_args.control_decimation <= 0:
            raise ValueError("--control-decimation must be positive.")
        applied_decimation = int(cli_args.control_decimation)
    else:
        applied_decimation = preserved_control_decimation(
            controller.control_decimation, original_timestep_s, applied_timestep_s
        )
    controller.control_decimation = applied_decimation
    return applied_decimation


def print_expected(source_path, row):
    print("Recorded trial")
    print(f"  source: {source_path}")
    print(
        f"  condition={row['condition_id']} trial={row['trial_index']} seed={row['seed']}"
    )
    print(
        f"  expected outcome={row['outcome']} failure={row['failure_mode']} "
        f"physical={row['success_platform']} usable={row['usable_success']}"
    )
    print(
        f"  sampled friction={float(row['friction']):.3f}, "
        f"mass={float(row['block_mass']):.3f}kg, "
        f"side={float(row['block_side_m']):.3f}m, "
        f"block_yaw={float(row['block_yaw_deg']):.2f}deg, "
        f"approach_yaw_noise={float(row['approach_yaw_noise_sample_deg']):.2f}deg"
    )


def main():
    args = build_parser().parse_args()
    if args.max_trial_wall_time_s <= 0.0:
        raise ValueError("--max-trial-wall-time-s must be positive.")
    manifest = load_manifest(args.results_dir)
    source_path, row = select_source_row(
        args.results_dir,
        args.condition_id,
        args.seed,
        args.trial_index,
    )
    height_case, sweep_condition = condition_from_manifest(
        manifest, args.condition_id
    )
    replay_args = build_replay_args(
        args,
        manifest,
        height_case,
        sweep_condition,
        row,
    )
    print_expected(source_path, row)

    controller = h1.create_go2_controller(
        repo_path=h1.GO2_RL_GYM_ROOT,
        policy_name=replay_args.policy,
        task="mujoco",
        ang_vel_frame=replay_args.ang_vel_frame,
    )
    model = mujoco.MjModel.from_xml_path(replay_args.xml)
    original_timestep_s = apply_model_overrides(model, args)
    apply_controller_overrides(controller, args, original_timestep_s, model.opt.timestep)
    data = mujoco.MjData(model)
    h1.configure_scene_geometry(model, data, replay_args)
    controller.reset()
    trial_index = int(row["trial_index"]) - 1

    if args.no_viewer:
        metric = h1.run_trial(
            controller, model, data, None, replay_args, trial_index
        )
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = 1
            viewer.cam.distance = 4.5
            if args.show_contacts:
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
            time.sleep(0.5)
            metric = h1.run_trial(
                controller, model, data, viewer, replay_args, trial_index
            )
            print(
                "\nREPLAY_COMPARISON "
                f"recorded={row['outcome']}/{row['failure_mode']} "
                f"replay={metric.outcome}/{metric.failure_mode}"
            )
            print("Viewer left open with physics paused at the final state.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.02)
            return

    print(
        "\nREPLAY_COMPARISON "
        f"recorded={row['outcome']}/{row['failure_mode']} "
        f"replay={metric.outcome}/{metric.failure_mode}"
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
