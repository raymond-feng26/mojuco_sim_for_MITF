"""Direct-platform height calibration for the H=1-v2 experiment.

The movable block is explicitly disabled in every trial.  The sweep therefore
measures the Go2 policy's direct climbing limit before any block size or mass
experiments are performed.
"""

import argparse
import copy
import os
import sys

import mujoco

import h1_physics_runner as h1


DEFAULT_XML = os.path.join(
    h1.GO2_RL_GYM_ROOT, "resources", "robots", "go2", "h1_step_bridge.xml"
)
DEFAULT_CSV = os.path.join(
    os.path.dirname(__file__),
    "diagnostics",
    "h1_v2",
    "h1_direct_platform_height_12_to_30cm.csv",
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Sweep direct platform climbing across a range of heights."
    )
    parser.add_argument("--xml", default=DEFAULT_XML)
    parser.add_argument("--policy", default=h1.DEFAULT_POLICY)
    parser.add_argument("--ang-vel-frame", choices=["raw", "local"], default="raw")
    parser.add_argument("--start-height-cm", type=float, default=12.0)
    parser.add_argument("--end-height-cm", type=float, default=30.0)
    parser.add_argument("--step-cm", type=float, default=1.0)
    parser.add_argument("--num-trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration", type=float, default=7.0)
    parser.add_argument("--speed", type=float, default=0.9)
    parser.add_argument("--hold-time", type=float, default=0.35)
    parser.add_argument("--friction-range", type=float, nargs=2, default=[0.75, 0.85])
    parser.add_argument("--approach-yaw-noise-deg", type=float, default=2.0)
    parser.add_argument("--target-yaw-deg", type=float, default=90.0)
    parser.add_argument("--success-yaw-limit-deg", type=float, default=20.0)
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--verbose-every", type=float, default=0.0)
    return parser


def height_values(start_cm, end_cm, step_cm):
    if start_cm <= 0.0 or end_cm <= 0.0:
        raise ValueError("Height bounds must be positive.")
    if step_cm <= 0.0:
        raise ValueError("--step-cm must be positive.")
    if end_cm < start_cm:
        raise ValueError("--end-height-cm must be at least --start-height-cm.")

    count = int(round((end_cm - start_cm) / step_cm))
    values = [start_cm + index * step_cm for index in range(count + 1)]
    if abs(values[-1] - end_cm) > 1e-8:
        raise ValueError("Height range must be divisible by --step-cm.")
    return values


def runner_args_from_sweep(args):
    runner_args = h1.build_parser().parse_args([])
    runner_args.xml = args.xml
    runner_args.policy = args.policy
    runner_args.ang_vel_frame = args.ang_vel_frame
    runner_args.no_viewer = True
    runner_args.goal = "platform"
    runner_args.block_enabled = False
    runner_args.num_trials = args.num_trials
    runner_args.seed = args.seed
    runner_args.duration = args.duration
    runner_args.speed = args.speed
    runner_args.hold_time = args.hold_time
    runner_args.friction_range = list(args.friction_range)
    runner_args.approach_yaw_noise_deg = args.approach_yaw_noise_deg
    runner_args.target_yaw_deg = args.target_yaw_deg
    runner_args.success_yaw_limit_deg = args.success_yaw_limit_deg
    runner_args.csv = args.csv
    runner_args.verbose_every = args.verbose_every
    return runner_args


def main():
    args = build_parser().parse_args()
    heights_cm = height_values(args.start_height_cm, args.end_height_cm, args.step_cm)
    if args.num_trials <= 0:
        raise ValueError("--num-trials must be positive.")
    if os.path.exists(args.csv) and not args.append:
        raise FileExistsError(
            f"Output already exists: {args.csv}. Use a new --csv path or --append."
        )

    base_args = runner_args_from_sweep(args)
    h1.validate_args(base_args)
    controller = h1.create_go2_controller(
        repo_path=h1.GO2_RL_GYM_ROOT,
        policy_name=base_args.policy,
        task="mujoco",
        ang_vel_frame=base_args.ang_vel_frame,
    )

    print("\nH=1-v2 direct platform-height sweep")
    print(
        f"  heights: {heights_cm[0]:g} to {heights_cm[-1]:g} cm, "
        f"step={args.step_cm:g} cm"
    )
    print(f"  trials per height: {args.num_trials}")
    print(
        f"  friction per trial: U({args.friction_range[0]:.2f}, "
        f"{args.friction_range[1]:.2f})"
    )
    print(
        f"  approach-yaw noise: U(-{args.approach_yaw_noise_deg:.1f}, "
        f"+{args.approach_yaw_noise_deg:.1f}) deg"
    )
    print(f"  csv: {args.csv}")

    summaries = []
    for index, height_cm in enumerate(heights_cm, start=1):
        condition_args = copy.copy(base_args)
        condition_args.platform_top_z = height_cm / 100.0
        model = mujoco.MjModel.from_xml_path(condition_args.xml)
        data = mujoco.MjData(model)
        h1.configure_scene_geometry(model, data, condition_args)

        print(f"\n=== Height {height_cm:g} cm ({index}/{len(heights_cm)}) ===")
        metrics = h1.run_trials(controller, model, data, None, condition_args)
        physical = sum(metric.success_platform for metric in metrics)
        usable = sum(metric.usable_success for metric in metrics)
        summaries.append((height_cm, physical, usable, len(metrics)))
        print(
            f"HEIGHT_SUMMARY height_cm={height_cm:g} "
            f"physical={physical}/{len(metrics)} usable={usable}/{len(metrics)}"
        )

    print("\nDIRECT_HEIGHT_SWEEP_SUMMARY")
    print("height_cm  physical  continuation_ready")
    for height_cm, physical, usable, total in summaries:
        print(f"{height_cm:8.2f}  {physical:>3}/{total:<3}  {usable:>3}/{total:<3}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileExistsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)