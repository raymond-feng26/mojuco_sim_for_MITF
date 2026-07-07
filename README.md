# MuJoCo Go2 Reconfiguration Demo

This repository contains a MuJoCo simulation demo for a Unitree Go2 quadruped
executing a scripted reconfiguration path with movable blocks. The main demo is
`sequence.py`: it teleports blocks into the robot path and drives a learned
velocity-tracking policy through a multi-platform route.

The current working demo policy is:

```text
go2_rl_gym/deploy/pre_train/go2/go2_moe_cts_v3.3_185k_0.6828_robotlab.pt
```

## What The Demo Shows

The robot:

1. Climbs onto a teleported block.
2. Crosses several platforms and block/platform transitions.
3. Descends back to the ground.
4. Turns, climbs back through another branch of the arena.
5. Finishes by climbing onto `plane4`.

This is a qualitative simulation demo. The current policy is highly sensitive
to friction, contact phase, teleport height, yaw tolerance, and trigger
positions. Do not treat one successful run as evidence of robust real-world
locomotion.

## Requirements

Use Python with these core packages available:

```bash
pip install mujoco numpy torch
```

The code has been developed and tested on Windows from the repository root.
GPU is not required for running the MuJoCo policy demo, only for training.

## Run The Main Simulation

From the repository root:

```bash
python sequence.py --policy go2_moe_cts_v3.3_185k_0.6828_robotlab.pt --sequence-profile robotlab
```

By default, this opens the MuJoCo viewer. Watch the viewer window while the
terminal prints phase-by-phase progress. At the end, the viewer is left open
with physics paused at the final state.

Useful options:

```bash
# Run without a viewer, useful for quick pass/fail checks.
python sequence.py --policy go2_moe_cts_v3.3_185k_0.6828_robotlab.pt --sequence-profile robotlab --no-viewer

# Explicitly set arena friction. The tuned demo uses the default 3.0.
python sequence.py --policy go2_moe_cts_v3.3_185k_0.6828_robotlab.pt --sequence-profile robotlab --friction 3.0

# Start from a different y coordinate.
python sequence.py --policy go2_moe_cts_v3.3_185k_0.6828_robotlab.pt --sequence-profile robotlab --start-y -2.8
```

`--sequence-profile auto` also selects the RobotLab profile when the policy name
contains `robotlab` or `v3.3`, but using `--sequence-profile robotlab` is clearer
for demos.

## Expected Output

A successful run prints phases through:

```text
PHASE 21: climb forward onto plane4
PHASE 21B: settle deeper onto plane4
SEQUENCE COMPLETE
```

If the run fails, the terminal usually tells which phase timed out or where the
robot fell. The most fragile parts are:

- Phase 7: turning on block1 before climbing plane2.
- Phase 18: moving to the plane3 lane while keeping yaw close enough to 0 deg.
- Phase 21: climbing plane4 without drifting off the side.

## Important Files

```text
sequence.py
```

Main scripted demo. It handles block teleports, phase transitions, velocity
commands, and MuJoCo viewer startup.

```text
go2_rl_gym/Go2RLController.py
```

Standalone TorchScript policy controller for MuJoCo. It builds the 45D
observation, runs policy inference, and applies PD control.

```text
go2_rl_gym/resources/robots/go2/arena.xml
```

MuJoCo arena used by `sequence.py`.

```text
go2_rl_gym/deploy/pre_train/go2/
```

Policy checkpoints used by deployment scripts.

```text
AGENTS.md
```

Detailed project notes, tuning history, failure modes, retraining attempts, and
current RobotLab policy caveats.

## Notes For Tuning

The current RobotLab demo path is very brittle. In particular:

- Early fragile teleports intentionally do not use the visual drop extra:
  `initial_block2_visual_drop_extra_z = 0.0`,
  `block1_plane1_visual_drop_extra_z = 0.0`, and
  `block2_plane2_visual_drop_extra_z = 0.0`.
- Later teleports use a small visual drop effect:
  `teleport_visual_drop_extra_z = 0.08`.
- Phase 18 yaw tolerance is intentionally loose at `6 deg`; a tighter value can
  make the robot stop on plane1 and timeout.
- Phase 21 uses a dynamic centerline/yaw command to keep the robot near
  `x = 3.10` while climbing plane4.

See `AGENTS.md` for the current full parameter notes before changing these
values.

## Training

Training is not required to run the demo. The IsaacGym training stack is under
`go2_rl_gym/`, but it requires a CUDA-capable NVIDIA GPU and a compatible legacy
IsaacGym/PyTorch environment. See `AGENTS.md` for the retraining attempt log and
environment notes.
