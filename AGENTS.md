# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Project Overview

**Unitree Go2 quadruped robot RL training and deployment in MuJoCo.** Three modules share policies but use different training backends:

| Module | Training Backend | Deployment |
|--------|-----------------|------------|
| go2_rl_gym | IsaacGym | MuJoCo (primary) |
| unitree_rl_mjlab | mjlab (Isaac Lab + MuJoCo) | C++ / Real robot |
| go2_data | — | Pre-trained checkpoints |

**Current focus**: Path-planning algorithm validation for a paper. Robot encounters a 2-unit obstacle (untraversable), algorithm plans to find a 1-unit stepping stone. Robot cannot pick up objects → block is **teleported** to robot's path. Need: Go2 can climb a 1-unit tall **isolated** block (arena.xml/block2, now 9cm).

## Architecture

```
go2_rl_gym/                     # Primary module
├── Go2RLController.py          # Standalone controller for raw MuJoCo
├── legged_gym/envs/go2/        # Env configs (go2, go2_cts, go2_moe_cts, etc.)
│   └── go2_config.py           # All task configs: GO2Cfg, GO2CfgPPO, GO2CfgCTS...
├── rsl_rl/                     # PPO/CTS algorithm implementations
├── deploy/pre_train/go2/       # Pre-trained policies (.pt) — production subset
├── deploy/deploy_mujoco/       # MuJoCo deployment (deploy_go2.py, utils.py)
└── legged_gym/utils/terrain.py # Terrain generator (key file for fine-tuning)

go2_data/                       # Policy checkpoints (from HuggingFace) — full collection
├── go2_moe_cts_137000_0.6713/
├── go2_moe_cts_high_slope_thre_164k_0.6715_20260419/  # ← CURRENT DEFAULT
│   ├── model_164000.pt          # Full IsaacGym checkpoint (for fine-tune resume)
│   └── policies/policy.pt       # TorchScript (for deploy)
├── go2_dwaq_119.5k_0.5054/     # Domain Randomization variant
└── ... (9 policies total)

unitree_rl_mjlab/               # Alternative training framework
└── src/tasks/velocity/         # Velocity tracking tasks
```

## Common Commands

### Training
```bash
python legged_gym/scripts/train.py --task=go2_moe_cts --num_envs 8096 --headless
python legged_gym/scripts/train.py --task=go2 --num_envs 128 --resume --load_run <run_name>
python legged_gym/scripts/train.py --task=go2 --num_envs 8  # Debug
```

### Policy Evaluation
```bash
python legged_gym/scripts/play.py --task=go2_moe_cts --num_envs 8
python deploy/deploy_mujoco/deploy_go2.py  # MuJoCo with Xbox gamepad
```

### Policy Export
Play exports to `logs/{exp}/{date}/exported/policies/`:
- `policy.pt` — TorchScript (Python deployment)
- `policy.onnx` — ONNX (C++ / Sim2Real)

## Go2RLController (Go2RLController.py)

Standalone controller using raw MuJoCo `MjModel`/`MjData`.

### Observation Vector (45 dims)
```
raw_ang_vel(3) + gravity(3) + cmd(3) + qj(12) + dqj(12) + prev_action(12)
```
- For the current exported MuJoCo policy, angular velocity must match upstream
  `deploy_go2.py`: use raw MuJoCo `qvel[3:6]`, scaled by `ang_vel_scale`.
- `Go2RLController(ang_vel_frame="local")` is kept only as a regression/debug
  option. It made yaw=90 arena/block2 climbs unstable on 2026-06-25.

### MuJoCo Joint Indexing
- `qpos[7:19]` — 12 joint positions
- `qvel[6:18]` — 12 joint velocities
- Joint order: FL, FR, RL, RR (hip, thigh, calf per leg)

### Control Flow
1. Policy inference every 10 steps (50Hz command rate)
2. Action → target: `target_q = action * 0.25 + default_angles`
3. PD torque: `tau = (target_q - q) * kp + (target_dq - dq) * kd`

### Default Joint Angles
```python
[0.1, 0.8, -1.5,  -0.1, 0.8, -1.5,  0.1, 1.0, -1.5,  -0.1, 1.0, -1.5]
#   FL_hip, FL_thigh, FL_calf,  FR_*,  RL_*,  RR_*
```

### MoE Policy Handling
Some policies return tuple `(action, (weights, latent))`:
```python
if isinstance(result, tuple):
    action, _ = result
```

### Yaw P-Control (added during this debugging session, **DETRIMENTAL — DO NOT USE**)
`step()` accepts optional `target_yaw` parameter for P-control heading:
```python
tau = controller.step(model, data, command=cmd, target_yaw=π/2)
# cmd[2] gets overwritten by: clip((target_yaw - current_yaw) * 0.5, -0.3, 0.3)
```

**⚠️ Tested 2026-06-23: yaw control makes block2 climbing WORSE, not better.**
- With yaw control: robot walks straight to block2 center but front legs fail to commit
- Without yaw control: robot drifts right naturally, but front legs **DO** get on the block
- **Root cause**: Policy was trained with coupled (vx, vy, wz) command distributions. Overriding only `cmd[2]` breaks the internal coherence the policy expects. The policy needs to see a consistent command vector that matches its training distribution.
- **Verdict**: Code remains in controller for experimentation, but **disable for any actual deployment**. See `test_with_block2.py:80-87` for the test that proved this.

### Absolute Path Support (added during this session)
`create_go2_controller(policy_name=<abs_path>)` — no need to copy policies into `deploy/pre_train/go2/`.

## Terrain Files (go2_rl_gym/resources/robots/go2/)

| File | Description |
|------|-------------|
| `flat.xml` | Flat ground — simplest, robot walks reliably |
| `arena.xml` | Complex arena with multiple platforms and blocks |
| `stairs.xml` | Continuous ascending/descending stairs |
| `cross_stairs.xml` | Stairs with arch pattern |
| `cross_slope.xml` | Sloped terrain |
| `race_track.xml` | Race track with obstacles |

### arena.xml Key Elements (CORRECTED — MuJoCo box size is HALF-extent)
- `block2`: body pos currently `(0.9, -0.4, 0.045)` in `arena.xml`, but `sequence.py` first resets it to original `(0, -1, 0.045)` and then teleports it. Geom half-size is `0.4 0.4 0.045` => **0.8m x 0.8m x 0.09m block**, mass=15kg.
- `plane3`: `[3.1, 0.4, 0.25]` — 25cm platform
- `plane4`: `[3.1, 2.0, 0.35]` — 35cm platform
- `block3`: `[3.8, -1.4, 0.5]` — 50cm block
- Start position: `[0, -1.8, 0.4]` facing `[0.7071, 0, 0, 0.7071]` (toward block2)

## Available Policies (go2_data/)

| Policy | Score | Type | Notes |
|--------|-------|------|-------|
| `go2_moe_cts_high_slope_thre_164k_0.6715` | **0.6715** | MoE + CTS | **CURRENT DEFAULT** in `Go2RLController.py:185` |
| `go2_moe_cts_137000_0.6713` | 0.6713 | MoE + CTS | Tied best score |
| `go2_moe_cts_self_103.5k_0.6669` | 0.6669 | MoE + CTS + self-collision | |
| `go2_ac_moe_cts_115k_0.6509` | 0.6509 | Actor-Critic MoE | |
| `go2_moe_ng_cts_79k_0.6519` | MoE + NG | "no gravity noise"? | |
| `go2_mcp_cts_91k_0.6399` | MCP + CTS | | |
| `go2_cts_vanilla2_103.5k_0.5786` | Vanilla CTS | | |
| `go2_cts_150k` | Vanilla CTS | in `deploy/pre_train/go2/` | |
| `go2_moe_cts_137k_0.6739` | MoE + CTS | in `deploy/pre_train/go2/` | |
| `go2_dwaq_119.5k_0.5054` | DWAQ (Domain Rand.) | **DO NOT USE** — incompatible config (see Issues) | |
| `go2_him_21k_0.5379` | HIM | Undertrained (21k iter) | |

## Issues and Solutions (Timeline)

### Current Status (2026-06-26)

**Block climbing is no longer the main blocker.** The major root cause was an
observation mismatch in `Go2RLController.py`: the custom controller used
local/body-frame angular velocity, while upstream `deploy_go2.py` feeds raw
MuJoCo `qvel[3:6]` angular velocity into the policy. With
`ang_vel_frame="raw"` as the default, the original arena block2 climb works:

- `test_with_block2.py --duration 8`: original arena approach, block2 at
  `(0, -1)`, robot start near `(0, -2.8)`, yaw=90 deg, succeeds.
- `climb_geometry_test.py --scene box_7cm_movable --mass 15 --duration 6`:
  succeeds, with minor stumbling.
- `box_climb_sanity.py --mode movable --friction 3.0 --mass 15`: succeeds.
- Static-box controls also pass now, though movable/freejoint block2 remains
  the realistic stepping-block setup for planner validation.

Residual small issues, **not current blockers**:

1. After climbing, Go2 can drift/yaw slightly and walk a bit crooked. This is
   acceptable for now unless future experiments need precise post-climb pose.
2. Foot/collision geometry appears partially embedded in the floor/block in
   MuJoCo viewer. This likely contributes to visual penetration on stairs or
   blocks, but it is a MuJoCo/model contact-geometry cleanup issue, not a
   Step-0 blocker.

Older notes below about block2 being a policy capability limit are superseded
by the raw-angular-velocity fix.

### Sequence Notes (2026-06-26)

- Highest reliable isolated block2 climb so far is 9cm. Arena z-levels now use
  0.09m per graph unit: z=1 is 9cm, z=2 is 18cm, etc.
- `arena.xml/block2` is now a 0.8m x 0.8m x 0.09m freejoint box:
  body center z=0.045, geom half-size `0.4 0.4 0.045`, mass=15kg.
- For planner validation, `sequence.py` intentionally resets block2 to the
  original spawn center `(0, -1, 0.045)` first, then teleports it above
  `(0.9, -0.4)` and lets it fall to `(0.9, -0.4, 0.045)` before Go2 walks
  onto it.
- To avoid the diagonal-climb stumble, `sequence.py` does not use body-frame
  `vy` for the staging approach. It computes the yaw angle from the current
  robot position to the staging point, turns to that yaw, walks straight with
  `[vx, 0, 0]`, then aligns yaw to 90 deg before climbing. Default staging is
  x=0.9 and 0.65m before the block's front edge
  (`SequenceConfig.approach_gap = 0.65`).
- Do not make the approach-zone trigger too wide: early yaw=90 alignment makes
  the dog walk diagonally into block2 and fail. Current best defaults in
  `SequenceConfig` are `approach_gap = 0.65`,
  `approach_y_tolerance = 0.06`, and `approach_x_tolerance = 0.25`.
  This is very brittle: x tolerance 0.25 can climb, while 0.24 has failed.
- Ground/pre-climb yaw alignment uses smoother walking turns by default:
  `align_turn_vx = 0.45`, `align_turn_speed = 1.2`, and a short zero-wz
  `align_exit_transition = 0.20` into straight walking. This reduces the
  post-turn collapse seen with sharper/near-in-place turns.
- Low or zero forward commands can still make the policy collapse during phase
  changes. Use immediate/high gait commands (`vx ~= 1.0`) for approach.
- During the visual block-drop wait, default `drop_wait_vx` is 1.0 so the
  robot keeps a normal gait instead of standing still and going soft.
- On-block turning should use gait-turn commands, not pure in-place yaw:
  `[turn_vx=0.10, 0, wz=+/-1.8]`. On-block yaw realignment is disabled in
  `SequenceConfig` by default; enable only for explicit tests.
- Do not cut yaw command abruptly after a turn. Blend out of the last turn
  command into the next walking command with a zero-wz transition to avoid the
  "legs go soft" collapse.
- `sequence.py` command-line args are intentionally limited to runtime/debug
  options (`--no-viewer`, `--friction`, `--ang-vel-frame`, `--start-y`).
  Sequence tuning values are fixed in `SequenceConfig` instead of being exposed
  as one-off flags.
- Current first real sequence step: drop-teleport block2 to `(0.9, -0.4)`,
  walk to the front of it, face yaw=90 deg, climb straight onto it, then keep
  walking forward onto plane1. Plane1 success is now slightly deeper than the
  front edge (`plane1_goal_offset = 0.55`).

### ✅ Fixed Issues

1. **Time calculation bug**: `steps = int(duration_s / CONTROL_DT)` was wrong
   - Fixed: `steps = int(duration_s / SIM_DT)` — uses physics timestep

2. **Slow motion simulation**: Removed wall-clock sync
   - Physics now runs as fast as possible (like deploy_go2.py)

3. **Slipping on floor**: Added friction increase (friction_coef=2.5)

4. **Simulation instability (NaN in CTRL)**: Fixed by correct time calculation and friction

5. **Yaw drift during walking** (added 2026-06-23): Added `target_yaw` P-control to `Go2RLController.step()`. Helps when robot needs to approach a specific heading (e.g., facing block2 center). See `test_with_block2.py:80-87`.

6. **Diagnostic visibility** (added 2026-06-23): Wrote `diagnose_block2.py` to record CSV+plots of body state, joints, actions, and foot contacts during block2 attempts. Revealed the true failure mode (see "Diagnostic Findings" below).

### ⚠️ Unresolved Issues

#### 1. Cannot reliably climb isolated block2 (7cm) — ROOT CAUSE IDENTIFIED

**Initial hypothesis** (now superseded): "Policy trained on continuous stairs, not isolated blocks"

**Actual failure mode** (from `diagnose_block2.py` analysis):
- Robot **DOES climb** front legs onto block2 (body z rises to ~0.39m, expected ~0.435m on top)
- **Body rolls to the right** and falls off the right side of the block2
- Right legs (or right-side geometry) hit block2's right edge, causing imbalance
- `1e34` action values seen in CSV are **downstream of the fall** (policy sees degenerate upside-down state, outputs garbage). Not the cause.

**Why block2 fails but stairs work**:
- `test_stairs.py` uses **friction=3.0**, `test_with_block2.py` uses **friction=2.5** — grip difference on edges
- Stairs have continuous geometry (no isolated edge)
- block2 has a 90° vertical edge that catches the robot's right-side legs

**Yaw control fix** (added 2026-06-23): Reduced the failure but did not eliminate it. Robot now makes multiple attempts, but **rear leg commit still fails** at the end.

**Verdict**: This is **policy capability limit**, not controllable via cmd/approach tweaks. **Requires retraining** to add "isolated single block" to the training distribution.

#### 2. Robot "flies" when off-balance
- When balance is lost, robot launches into air
- Real Go2 is heavier (~15kg), simulation model may be too light
- Cannot simply increase mass in go2.xml without affecting policy accuracy

#### 3. Legs "go soft" after standing (sequence.py only)
- **Symptom**: After standing still (cmd=[0,0,0]) for a while, legs suddenly weaken, robot collapses, then gets up and walks normally
- **Location**: Phase transition from stand (cmd=[0,0,0]) to walk (cmd=[1,0,0])
- **Hypotheses**:
  1. Policy enters "dormant" state during long zero-command stand
  2. Sudden command change (0→1 m/s) causes policy to output conflicting actions
  3. Joint torques drop because policy expects non-zero commands
- **Potential solutions**:
  1. Reduce stand duration (don't let robot stand too long)
  2. Use command ramp-up: start with cmd=[0.3, 0, 0] for 0.5s, then increase to [1, 0, 0]
  3. Insert small "pre-walk" command before full forward speed
  4. Keep robot moving with small non-zero commands instead of complete stop

#### 4. DWAQ policy doesn't work (identified 2026-06-23)
- Tried `go2_dwaq_119.5k_0.5054.pt` — robot couldn't take one step
- **Root cause**: Each policy has its own `go2.yaml` config (scaling, default angles, etc.). DWAQ was loaded with high_slope_thre's config → observations mis-scaled → policy outputs garbage
- **Fix**: Would need DWAQ's specific config, which is not available
- **Conclusion**: Don't try other policies without their matching config

#### 5. Yaw P-control is detrimental to block2 climbing (2026-06-23)
- Added `target_yaw` P-control to `Go2RLController.step()` to make robot face block2 center
- **Symptom**: With yaw control, robot walks straight to block2 but **front legs fail to commit** to climbing
- **Without yaw control**: Robot drifts right naturally, but front legs **DO** get on the block (better!)
- **Root cause**: Policy is trained on the joint distribution of `(vx, vy, wz)` commands. Overriding only `cmd[2]` with P-control output breaks the policy's internal coherence. The policy expects a consistent cmd vector that matches its training distribution; injecting a decoupled `cmd[2]` confuses the policy.
- **Lesson**: Do not partially override the command vector. The policy's outputs depend on the full cmd vector being coherent.
- **Verdict**: yaw control code remains for experimentation but should be **disabled** for actual deployment.

## Diagnostic Findings (2026-06-23)

`diagnose_block2.py` records 8-panel plots of every block2 attempt:

| Panel | What it shows | Key insight |
|---|---|---|
| 1. Top-down trajectory | Robot's x/y path | Robot veers right of block2 center (yaws drift) |
| 2. Body height | z over time | Climbs to 0.39m (not 0.435 = full top) |
| 3. Pitch & Roll | Orientation | Roll spikes to +150° when falling off right |
| 4. Foot contact | Which foot is on block2 | **EMPTY** — sampling missed brief contacts |
| 5. Front leg joints | Hip/thigh/calf angles | Spike to extreme values before fall |
| 6. Rear leg joints | Same | Same |
| 7. Actions (FL leg) | Policy outputs | **1e34 scale** — but only AFTER fall (post-5.4s) |
| 8. Distance to block2 | Closing speed | Min ~0.15m, then bounces back |

**Action explosion timeline** (from `check_actions.py`):
- t=0-3s: |actions| < 2 (normal walking)
- t=3-4s: |actions| ~2-3 (climbing)
- t=4-5s: |actions| grows to ~10 (falling, roll increasing)
- t=5.0s: max=28 (z=0.095, roll=145° — already capsized)
- t=5.44s: max=1e10 (z=0.095, roll=142° — degenerate state)
- t=5.43s: max=2.3e9 (just before explosion)

**Conclusion**: 1e34 actions are NOT the cause — they're the policy's response to being in a physically impossible state (upside down, joints at extremes). Fix the rolling-off-right issue, not the actions.

## Test Scripts

| Script | Friction | Yaw Ctrl | Purpose | Status |
|--------|----------|----------|---------|--------|
| `simple_walk_test.py` | default | no | Minimal walking test (flat) | ✅ Works |
| `test_arena_flat.py` | default | no | Walking on arena floor | ✅ Works |
| `test_stairs.py` | **3.0** | no | Climbing continuous stairs | ✅ Works (mostly) |
| `test_with_block2.py` | **2.5** | **NO** (yaw control tested but detrimental — removed 2026-06-23) | Attempt to climb block2 | ⚠️ Partial — front legs on, rear fails |
| `sequence.py` | default | no | Multi-phase navigation demo | ⚠️ Leg soft issue on phase change |
| `diagnose_block2.py` | 2.5 | no | **NEW** — diagnostic recording | Headless data collection |

### `test_with_block2.py` Notable Changes (2026-06-23)
1. Block friction raised from 2.0 to 2.5 (still less than stairs' 3.0 — try 3.0?)
2. Added yaw P-control pointing toward block2 center every step
3. Print format: `t=Xs, z=Y.YYYm, dist=Z.ZZm [ <-- ON TOP]`
4. ON TOP threshold: `pos[2] > 0.42` (climbing reaches ~0.39, on-top would be ~0.435)

## Verified Working Configurations

| Test | Command | Terrain | Result |
|------|---------|---------|--------|
| `simple_walk_test.py` | `cmd=[1, 0, 0]` | flat.xml | ✅ Works |
| `test_arena_flat.py` | `cmd=[1, 0, 0]` | arena.xml (no blocks) | ✅ Works |
| `test_stairs.py` | `cmd=[1, 0, 0]` | stairs.xml, friction=3.0 | ✅ Works (front legs up) |
| `test_with_block2.py` | `cmd=[1, 0, 0]` | arena.xml + block2, friction=2.5 | ⚠️ Front legs climb (z=0.39), rear legs fail to commit |

## Key Insights

1. **Policy is velocity-tracking, not position-based**: Use constant commands, not position feedback
2. **Do NOT override parts of the cmd vector**: Policy was trained on joint `(vx, vy, wz)` distribution; partially overriding `cmd[2]` with P-control breaks policy coherence (see Issue #5)
3. **Walking and turning should be separate phases** (or accept natural drift)
4. **Robot DOES climb** on block2 with current policy — it just rolls off the right side
5. **Action explosions are symptoms, not causes** — fix the underlying state, not the policy output
6. **Don't swap policies without matching config** — DWAQ with high_slope_thre config = garbage
7. **Training distribution matters**: Policy has `discrete_obstacles` in curriculum (10% weight, 20 rects/terrain) but apparently not enough to handle **single isolated** block geometry

## Potential Solutions for Climbing

1. ~~Use stairs.xml instead of block2~~ — Doesn't work, paper requires isolated block
2. ~~Widen block2 to 0.75m+~~ — Block2 is already 1.0m × 1.0m, geometry is fine
3. ~~Add second smaller step before block2~~ — Would change paper's experimental setup
4. **✅ Retrain policy** with isolated single block in curriculum (currently planned)
5. Increase robot inertia — Affects policy accuracy, last resort

## Potential Solutions for Phase Transitions

1. **Command ramp-up**: Don't switch commands abruptly
   - Instead of `[0,0,0]` → `[1,0,0]`, use `[0,0,0]` → `[0.3,0,0]` → `[1,0,0]`
2. **Never stand still for >1s**: Keep small forward command to maintain posture
3. **Pre-warm-up**: Small oscillating commands before main action
4. **Continuous motion**: Avoid complete stops between phases

## Fine-tuning Plan (for block2 climbing)

**Status update 2026-07-02:** the aggressive obstacle-weight version in this
section was tried as a 1000-iteration smoke fine-tune and regressed MuJoCo gait
turning. Use the later `Retraining Attempt Log (2026-07-01 to 2026-07-02)` and
its conservative-B config for the active next attempt.

**Goal**: Make `go2_moe_cts_high_slope_thre_164k_0.6715` policy capable of climbing a 1.0m × 1.0m × 0.07m isolated block from flat ground.

**Strategy**: Add isolated single-block scenarios to training distribution and fine-tune from existing 164k checkpoint.

### Required Code Changes (NOT YET MADE)

#### A. `legged_gym/utils/terrain.py:138-141`
```python
# Original:
num_rectangles = 20
rectangle_min_size = 1.
rectangle_max_size = 2.

# Change to:
num_rectangles = 3          # Sparser rectangles (closer to "isolated" feel)
rectangle_min_size = 0.8    # Match block2's 1m size
rectangle_max_size = 1.5
```

#### B. `legged_gym/envs/go2/go2_config.py:91` (terrain_proportions)
```python
# Original:
terrain_proportions = [0.05, 0.20, 0.05, 0.25, 0.10, 0.20, 0.0, 0.0, 0.15]
#             wave    slope  rough  up_st  dwn_st OBS   stones gap  flat

# Change to (more weight on obstacles):
terrain_proportions = [0.05, 0.10, 0.05, 0.15, 0.10, 0.40, 0.05, 0.05, 0.05]
#                                                ^^^^ 20%→40%
```

### Training Command (planned)
```bash
python legged_gym/scripts/train.py \
    --task=go2_moe_cts \
    --num_envs 4096 \
    --resume \
    --load_run go2_moe_cts_high_slope_thre_164k_0.6715 \
    --checkpoint 164000 \
    --max_iterations 264000      # 164k + 100k fine-tune
```

### Hardware Requirements
- **NVIDIA GPU required** (IsaacGym is CUDA-only)
- Recommended: RTX 3090 / 4090 (24GB VRAM)
- PyTorch 2.1.0 + cu118 (avoid newer torch; IsaacGym compatibility)
- numpy==1.23.5 (IsaacGym breaks on numpy>=1.24)

### Time Estimate
- 100k fine-tune @ 4096 envs on RTX 3090: ~3-4 hours
- 150k fine-tune: ~5-6 hours
- Export + download + test: 30 min

### Pre-training Lessons (from previous mjlab attempt, see `2026-06-23-130803-...txt`)
- Do NOT use torch 2.4.0 (rsl-rl-lib 5.0.1 requires >=2.6.0)
- For mjlab, driver 570 + torch 2.12.1 + CUDA 13.0 was incompatible
- For IsaacGym, stick with torch 2.1.0+cu118 + numpy 1.23.5
- mjlab's `warp-lang` package conflicts with PyPI `warp` package — use `pip install warp-lang==1.14.0 --force-reinstall --no-deps`
- mjlab's `--agent.resume` expects boolean: `--agent.resume True`

## Original Policy Safety
- ✅ `deploy/pre_train/go2/go2_moe_cts_high_slope_thre_164k_0.6715.pt` (local) — **NEVER touched by training**
- ✅ `go2_data/go2_moe_cts_high_slope_thre_164k_0.6715_20260419/policy.pt` — **NEVER touched**
- Training creates new run dir: `logs/<task>/<new_timestamp>/`
- For resume, copy `model_164000.pt` to `logs/go2_moe_cts_high_slope_thre_164k_0.6715/model_164000.pt` on training machine

## Key Code Reference Points
- `Go2RLController.py:43` — Policy load (`torch.jit.load`)
- `Go2RLController.py:46` — 45-dim observation definition
- `Go2RLController.py:153-179` — `step()` method (now with optional `target_yaw`)
- `Go2RLController.py:185` — Default policy name
- `Go2RLController.py:196-209` — Policy path resolution (supports absolute paths)
- `terrain.py:97-103` — Hard/easy difficulty scaling
- `terrain.py:138-141` — discrete_obstacles terrain config (TO MODIFY)
- `legged_robot_config.py:38` — terrain_proportions (TO MODIFY)
- `go2_config.py:91` — terrain_proportions for go2_moe_cts (TO MODIFY)
- `arena.xml:54-57` — block2 definition (0.8m x 0.8m x 0.09m)

## Sequence Brittleness Update (2026-06-29)

### Archived diagnostic state

Current sequence debugging artifacts were archived under
`archive/2026-06-29-sequence-brittleness/` before cleanup:

- `sequence.before_cleanup.py`
- `arena.before_cleanup.xml`
- `AGENTS.before_cleanup.md`
- `analyze_sequence_diagnostics.py`
- `diagnostics/sequence_current.csv`
- `diagnostics/sequence_original.csv`
- `diagnostics/sequence_pre_p2b3p5.csv`

The main `sequence.py` was then cleaned back to a runtime-only script. The
temporary CSV recorder, arena-variant runtime overrides, and diagnostic CLI
flags were removed from the main path.

### Current arena geometry after cleanup

Use the current/tight arena geometry in `go2_rl_gym/resources/robots/go2/arena.xml`:

- `plane2`: body pos `(2.65, -2.0, 0.09)`, geom half-size `(1.35, 1.0, 0.09)`;
  x range `[1.30, 4.00]`.
- `plane5`: body pos `(3.2, -1.8, 0.27)`, geom half-size `(0.8, 0.8, 0.09)`;
  x range `[2.40, 4.00]`.
- `block3`: body pos `(3.6, -1.4, 0.45)`, geom half-size `(0.4, 0.4, 0.09)`;
  x range `[3.20, 4.00]`.
- `block1` runtime teleport target in `sequence.py`: `(0.9, -2.0)`;
  with half-size `0.4`, its right edge is `x=1.30`, touching plane2 left edge.
- `block2` runtime plane2 teleport target in `sequence.py`: `(2.0, -2.1, 0.225)`;
  with half-size `0.4`, its right edge is `x=2.40`, touching plane5 left edge.
- Block masses are restored to normal movable values after the one-ton test:
  `block1 mass=5.0`, `block2 mass=15.0`.

### Current cleaned sequence behavior

`sequence.py` now keeps only the active runtime path:

1. Drop-teleport `block2` into the first path at `(0.9, -0.4)`.
2. Approach, align to yaw 90 deg, climb block2, and walk onto plane1.
3. Walk deeper on plane1, drop-teleport `block1` to `(0.9, -2.0, 0.65)`.
4. Gait-turn toward block1 using a forward-moving turn, not in-place yaw.
5. Walk onto block1 and then teleport `block2` to `(2.0, -2.1, 0.225)`.
6. Left gait-turn on block1 toward yaw 0 deg.
7. Continue forward with `vx=1.5` to climb onto plane2 and keep moving.

Important current tuning values:

- Plane1 turn toward block1: `turn_vx=0.10`, `turn_speed=1.8`,
  stop target `-84 deg` to let the transition finish near `-90 deg`.
- Block1 climb trigger: `block1_goal_offset=0.28`.
- Block1 left turn: `after_block1_turn_vx=0.08`, `after_block1_turn_speed=2.0`.
- Plane2 climb and continuation: `after_block1_climb_speed=1.5`,
  `plane2_continue_speed=1.5`.
- No plane2 yaw realignment phase. It was removed completely because even a
  small correction phase caused leg softening or over-rotation before the next climb.

### Observed failure mode

The current policy is extremely sensitive to contact phase, edge geometry, and
small simulator changes. This is not just a bad x/y distance:

- The same nominal block2-to-plane5 spacing could pass once and fail later
  after unrelated arena edits, suggesting the policy is sitting on a narrow
  contact/phase basin rather than learning a robust stepping strategy.
- Changing `block1` and `block2` to one-ton masses made the sequence fail much
  earlier, including phase3. This shows the current behavior depends on movable
  block compliance and contact dynamics; it is not a robust geometric planner
  execution policy.
- After the block1 left turn, the robot often reaches plane2 with feet in an
  unfavorable gait phase. Front legs or rear legs can catch the plane2 edge,
  causing yaw drift, roll, or visual penetration at the seam.
- Expanding plane2 sometimes makes the climb look cleaner, but it can also
  change the available pre-contact stride and produce different failures. The
  issue is not monotonic with more space or less space.
- The policy is vulnerable to phase transitions. Removing the plane2 realign
  helped avoid one soft-leg failure mode but did not create reliable climbing.

Conclusion: stop treating geometry tweaks as the primary fix. Keep them only as
diagnostics. For a paper demo that needs repeatable multi-step obstacle
execution, this policy should be fine-tuned or retrained on the actual isolated
block/platform/turn distribution.

### Retraining direction

Start from the current best checkpoint
`go2_moe_cts_high_slope_thre_164k_0.6715` and fine-tune first. Do not switch to
another policy family unless its matching config is available. The new training
distribution must include:

- isolated 9cm blocks with free/movable contact,
- platform-to-block and block-to-platform transitions,
- narrow seams where two top surfaces meet,
- turning on top of small blocks/platforms using coherent gait-turn commands,
- randomized stride phase before edge contact,
- block mass/friction/contact-parameter randomization in realistic ranges,
- multi-step sequences rather than single isolated climbs only.

## Retraining Attempt Log (2026-07-01 to 2026-07-02)

### Remote training environment

A rented RTX 4090 container was made usable for the old IsaacGym training stack.
The base image advertised Python 3.8 but initially exposed Python 3.12/3.13; the
working path was to install Miniconda under `/data/miniconda3` and create:

```bash
conda create -n go2_isaac python=3.8 -y
conda activate go2_isaac
python -m pip install numpy==1.23.5
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
```

The container preloaded system Python 3.12 PyTorch libraries through
`LD_LIBRARY_PATH`, which broke conda torch with `undefined symbol:
_Py_NewReference`. The fix was to remove these paths and put the conda lib path
first:

```bash
export PYTHONNOUSERSITE=1
unset PYTHONPATH
unset PYTHONHOME
export LD_LIBRARY_PATH="$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '/usr/local/lib/python3.12/dist-packages/torch/lib' | grep -v '/usr/local/lib/python3.12/dist-packages/torch_tensorrt/lib' | paste -sd ':' -)"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
```

This was saved in `$CONDA_PREFIX/etc/conda/activate.d/clean_ld_library_path.sh`.
After that:

- `torch==2.1.0+cu118` imported correctly.
- `torch.cuda.is_available()` was `True`.
- GPU was `NVIDIA GeForce RTX 4090`.
- IsaacGym Preview 4 installed successfully from the uploaded NVIDIA package.
- `python -c "import isaacgym; from isaacgym import gymapi"` passed after adding
  `$CONDA_PREFIX/lib` for `libpython3.8.so.1.0`.

Repo installation on the remote should use `python -m pip`, not bare `pip`, and
should avoid dependency churn:

```bash
python -m pip install -e go2_rl_gym/rsl_rl --no-deps
python -m pip install -e go2_rl_gym --no-deps
```

### Resume smoke test

The original checkpoint was copied to the path expected by the training code:

```text
/data/summer_mujoco_sim/go2_rl_gym/logs/go2_moe_cts/go2_moe_cts_high_slope_thre_164k_0.6715/model_164000.pt
```

The following resume command reached IsaacGym GPU PhysX, built `gymtorch`,
constructed the MoE/CTS model, and loaded the checkpoint:

```bash
python legged_gym/scripts/train.py \
  --task=go2_moe_cts \
  --num_envs 64 \
  --resume \
  --load_run go2_moe_cts_high_slope_thre_164k_0.6715 \
  --checkpoint 164000 \
  --headless
```

### Failed aggressive v1 fine-tune

The first fine-tune attempt used the previously proposed aggressive isolated
obstacle mix:

```python
num_rectangles = 3
rectangle_min_size = 0.8
rectangle_max_size = 1.5
terrain_proportions = [0.05, 0.10, 0.05, 0.15, 0.10, 0.40, 0.05, 0.05, 0.05]
```

It was trained from the original `164000` checkpoint to `model_165001.pt` in run:

```text
logs/go2_moe_cts/Jul01_07-44-29_isolated_block_ft_smoke/model_165001.pt
```

Final logged values were not obviously catastrophic in IsaacGym:

- `Mean student reward` ended around `0.81`, though it swung from positive teens
  to below `-80` during the 1000-iteration smoke run.
- `Mean student episode length` ended around `1132`.
- `Mean episode terrain_level_obstacles` ended around `5.8751`.
- `tracking_lin_vel` and `tracking_ang_vel` did not collapse.

The policy was exported with:

```bash
python legged_gym/scripts/play.py \
  --task=go2_moe_cts \
  --load_run Jul01_07-44-29_isolated_block_ft_smoke \
  --checkpoint 165001 \
  --headless
```

Exported TorchScript was copied locally as:

```text
go2_rl_gym/deploy/pre_train/go2/policy_isolated_block_165001.pt
```

Local MuJoCo result: this policy regressed badly. It had trouble with the early
gait turns and could fall before reaching the climb. Do **not** continue
training from `model_165001.pt` for the current sequence. Treat it as a failed
aggressive fine-tune that caused command/turning distribution drift or
catastrophic forgetting.

### Active next attempt: conservative B

Use conservative B from the original `164000` checkpoint, not from `165001`.
The goal is to nudge obstacle geometry toward isolated blocks while preserving
the original command/terrain distribution that kept gait turns usable.

Active local code change:

```python
# go2_rl_gym/legged_gym/utils/terrain.py, discrete_obstacles branch
num_rectangles = 8
rectangle_min_size = 0.6
rectangle_max_size = 1.2
```

Keep `go2_config.py` terrain proportions at the original/default value:

```python
terrain_proportions = [0.05, 0.20, 0.05, 0.25, 0.10, 0.20, 0.0, 0.0, 0.15]
```

Recommended conservative-B smoke command:

```bash
python legged_gym/scripts/train.py \
  --task=go2_moe_cts \
  --num_envs 1024 \
  --resume \
  --load_run go2_moe_cts_high_slope_thre_164k_0.6715 \
  --checkpoint 164000 \
  --max_iterations 1000 \
  --run_name isolated_block_ft_B_smoke \
  --headless
```

Reject a checkpoint immediately if local MuJoCo shows regression in this order:

1. early ground gait-turn stability,
2. phase3 first block2 climb,
3. plane1 180-degree gait turn,
4. block1/plane2 climb.

Only if B preserves turning and basic block2/plane1 behavior should a longer
run be started, for example `--num_envs 4096 --max_iterations 20000`.

### Conservative B result and next C attempt (2026-07-02)

Conservative B trained cleanly in IsaacGym for 1000 iterations:

- `Mean student reward` ended around `15.87`.
- `Mean student episode length` ended around `1236`.
- `Mean episode terrain_level_obstacles` ended around `5.8159`.

However, the exported local MuJoCo policy still regressed enough to be unusable
as a sequence replacement:

- the first ground turn was OK,
- phase2 yaw alignment became crooked,
- phase3 approached/climbed block2 diagonally,
- the right rear leg caught during the climb,
- the robot did not smoothly continue onto plane1.

Conclusion: B was much healthier than aggressive v1, but 1000 iterations at the
default `1e-3` actor/student learning rates still moved the policy too far for
the brittle MuJoCo sequence.

Active next attempt C:

- Keep B obstacle geometry:

```python
num_rectangles = 8
rectangle_min_size = 0.6
rectangle_max_size = 1.2
```

- Keep original terrain proportions:

```python
terrain_proportions = [0.05, 0.20, 0.05, 0.25, 0.10, 0.20, 0.0, 0.0, 0.15]
```

- Lower `go2_moe_cts` learning rates in `GO2CfgMoECTS.algorithm`:

```python
learning_rate = 1e-4
student_encoder_learning_rate = 1e-4
```

Recommended C smoke command, still from original `164000`:

```bash
python legged_gym/scripts/train.py \
  --task=go2_moe_cts \
  --num_envs 1024 \
  --resume \
  --load_run go2_moe_cts_high_slope_thre_164k_0.6715 \
  --checkpoint 164000 \
  --max_iterations 1000 \
  --run_name isolated_block_ft_C_lr1e4_smoke \
  --headless
```

If C still regresses phase2/phase3, stop terrain-only fine-tuning and add an
explicit behavior-preservation/KL-style constraint or sequence-specific
curriculum; do not keep increasing obstacle difficulty.

### Conservative C result (2026-07-02)

Conservative C was trained from the original `164000` checkpoint, with B obstacle
geometry and lower actor/student learning rates:

```python
learning_rate = 1e-4
student_encoder_learning_rate = 1e-4
```

Run/checkpoint:

```text
logs/go2_moe_cts/Jul02_02-25-08_isolated_block_ft_C_lr1e4_smoke/model_165001.pt
```

Local MuJoCo result: still unusable for the current sequence. The first turn was
not the main issue, but the policy again failed around phase2 yaw alignment and
the sequence died before a clean phase3 climb. Lowering LR reduced the violence
of the regression but did not preserve the very narrow yaw/approach behavior the
script depends on.

Conclusion as of 2026-07-02:

- Do **not** continue terrain-only fine-tuning by changing only
  `num_rectangles`, obstacle sizes, terrain proportions, or learning rate.
- Do **not** continue from v1/B/C `165001` checkpoints for sequence validation.
- If training continues, start again from original `164000` and add an explicit
  behavior-preservation mechanism, for example KL/action distillation against
  the original policy on flat/turn/stair-like states, or a sequence-specific
  curriculum that directly includes the phase2 yaw alignment and phase3 climb
  transition.
- A useful fine-tune must be evaluated first on early gait-turn and phase3
  behavior before testing block1/plane2.

## External Policy Search Notes (2026-07-02)

An external-policy search was done as a last-resort alternative to retraining
the current checkpoint. These are leads, not verified replacements.

### Candidate ranking for this project

1. `legged_rl_lab`
   - Robot/framework: Unitree Go2/G1, Isaac Lab + RSL-RL, MuJoCo sim2sim.
   - Weights/config: reported Go2 checkpoints such as `model_54000.pt`,
     `model_68000.pt`, `model_69500.pt`, plus Go2 XML/assets/config in
     `deploy/go2_deploy/`.
   - Interface/terrain: velocity rough-terrain policy; Go2 deploy YAML exposes
     command ranges such as `vx`, `vy`, and yaw-rate; terrain configs include
     rough terrain, stairs/slopes/boxes/pits/stones-style generators.
   - Deployment format: RSL-RL `.pt`, exported Go2 `.pt`, sim2sim scripts.
   - Adaptation estimate: easiest external lead because it is already Go2 and
     MuJoCo-oriented. Still not proven on isolated movable stepping blocks.

2. Robot Parkour Learning
   - Robot/framework: Unitree Go1 release; training code for A1/Go2 in
     IsaacGym + legged_gym + RSL-RL.
   - Weights/config: `go1_ckpts` includes parkour checkpoint zips; repo includes
     `legged_gym`, `rsl_rl`, terrain/config code.
   - Interface/terrain: vision-based parkour policy; project explicitly covers
     climbing obstacles, gaps, crawling under barriers, squeezing/tilting, and
     running.
   - Deployment format: checkpoint zip/log-style; onboard deployment docs for
     Go1 and Go2 examples.
   - Adaptation estimate: best semantic match for discrete obstacle behavior,
     but released weights are Go1. For Go2 this likely means retraining or
     fine-tuning using their Go2 examples rather than direct drop-in use.

3. `Kyu3224/quadruped-locomotion-policy`
   - Robot/framework: Go1, Go2, ANYmal-C, Spot, Hound variants; Isaac Lab.
   - Weights/config: Hugging Face files reportedly include ONNX/PT policies;
     Go2 has flat PT and rough ONNX listed.
   - Interface/terrain: flat observation around 48 dims to 12 torque actions;
     rough observation includes height map features.
   - Deployment format: `.pt` and `.onnx`.
   - Adaptation estimate: attractive because Go2 rough ONNX may exist, but the
     model card lacks enough robot/config/eval details. High risk unless obs
     normalization, action scaling, default joints, PD gains, and terrain input
     format are reconstructed.

4. `quadruped_sim2sim`
   - Robot/framework: Unitree Go1; IsaacGym-trained policies ported to ROS2
     Gazebo.
   - Weights/config: policy folders such as `policy_model/dreamwaq/model_5000.pt`,
     `policy_model/himloco/model_10000.pt`, and WTW `ac_weights_last.pt`; Go1
     URDF/meshes included.
   - Interface/terrain: interactive `command_velocity`; Walk-These-Ways,
     DreamWaQ, HIMLoco-style rough/agile policies.
   - Deployment format: PyTorch `.pt` / `.jit`, ROS2 Gazebo controllers.
   - Adaptation estimate: medium-hard. Useful as controller reference, but Go1
     dynamics/config/Gazebo assumptions need porting.

5. Walk These Ways
   - Robot/framework: Unitree Go1, IsaacGym + RSL-RL.
   - Weights/config: README reports pretrained checkpoint in
     `runs/pretrain-v0`; repo includes Go1 gym/deploy/config resources.
   - Interface/terrain: command-conditioned gait/agility policy; stronger for
     gait generalization than block/stone climbing.
   - Deployment format: PyTorch checkpoint, Unitree SDK deployment.
   - Adaptation estimate: medium-hard. Mature command interface and deployment
     code, but not a discrete-obstacle policy.

6. Rapid Locomotion RL
   - Robot/framework: MIT Mini Cheetah + Go1, IsaacGym + RSL-RL.
   - Weights/config: pretrained run under `runs/rapid-locomotion/...`; robot
     resources included.
   - Interface/terrain: high-speed velocity locomotion, Grid Adaptive Curriculum,
     teacher-student adaptation.
   - Deployment format: PyTorch checkpoint/run folder and sim eval scripts.
   - Adaptation estimate: hard-ish. Good robust-locomotion baseline, less
     relevant to stepping stones/platform transitions.

7. Learning Visual Locomotion with Cross-Modal Supervision
   - Robot/framework: Unitree A1, ROS/real-robot deployment.
   - Weights/config: controller models such as `blind/mlp_1200.pt`,
     `prop_encoder_1200.pt`, plus vision variants and controller parameters.
   - Interface/terrain: joystick forward speed and yaw-rate; README reports
     blind stair ability around 19cm upstairs / 13cm downstairs.
   - Deployment format: PyTorch `.pt`, ROS1 A1 controller.
   - Adaptation estimate: hard. Strong stair clue, but A1-specific SDK/controller
     path and not a self-contained MuJoCo training package.

### External search conclusion

For direct replacement, only a Go2 policy with matching config, observation
normalization, action scaling, default joint angles, PD gains, and deployment
code is worth serious testing. Non-Go2 policies are more useful for reward,
terrain curriculum, and distillation ideas than as drop-in controllers. The
most practical external lead is `legged_rl_lab`; the most semantically relevant
training reference is Robot Parkour Learning.

### Local sequence testing note

`sequence.py` now supports policy selection without editing
`Go2RLController.py`:

```bash
python sequence.py --policy policy_isolated_block_165001.pt
```

Default remains `go2_moe_cts_high_slope_thre_164k_0.6715.pt`.

## RobotLab Policy Sequence Status (2026-07-07)

### Current working policy and command

The current locally tested policy is:

```text
go2_moe_cts_v3.3_185k_0.6828_robotlab.pt
```

Use the RobotLab sequence profile, or let `auto` select it from the policy name:

```bash
python sequence.py --policy go2_moe_cts_v3.3_185k_0.6828_robotlab.pt --sequence-profile robotlab
```

`Go2RLController.py` has also been adjusted for RobotLab-style exported
policies: call `policy.reset()` when available and update `last_action` from the
current inferred action immediately after inference. Keep these compatibility
details if testing RobotLab checkpoints.

### Current sequence reach

The RobotLab profile has reached the full current arena path through plane4:

1. Drop block2 into the first path and climb onto it.
2. Walk onto plane1, turn toward block1, return to the lane, and climb block1.
3. Teleport block2 onto plane2, turn on block1, climb plane2, and continue to
   plane5.
4. Teleport block3 to the ground target, turn 180 deg on plane5, return to the
   fixed plane5 lane `(2.85, -2.10)`, and descend from plane5 back to ground.
5. At the ground turn point `x <= 0.3`, turn to yaw 90 deg, teleport block1 to
   `(0.10, 1.10)`, and walk onto it.
6. During the block1 turn, teleport block3 onto plane1 at `(3.10, 1.20)`, turn
   to yaw 0 deg, climb from ground block1 onto plane1, move to the plane3 lane,
   climb plane3, turn to yaw 90 deg, and climb plane4.
7. After reaching plane4, drive a short final segment deeper onto plane4.

This path is not robust in the control-theory sense. It is a scripted
demonstration path that sits on a narrow contact and gait-phase basin.

### Important RobotLab sequence parameters

Do not tune these casually; several values are brittle.

- The phase6B block2-on-plane2 teleport target must remain
  `BLOCK2_PLANE2_TELEPORT_POS = (2.00, -2.10, 0.225)`.
- Early fragile teleports are intentionally **not** given the visual drop extra:
  `initial_block2_visual_drop_extra_z = 0.0`,
  `block1_plane1_visual_drop_extra_z = 0.0`, and
  `block2_plane2_visual_drop_extra_z = 0.0`.
- Later, less sensitive teleports keep the visual drop effect with
  `teleport_visual_drop_extra_z = 0.08`.
- Phase7 on block1 is especially sensitive. If phase6 stops with legs partly
  outside block1, the yaw turn will drift and the robot falls before plane2.
  The observed bad state was approximately `pos=(0.68, -2.28), yaw=-1 deg`
  after the turn, followed by `z=0.28` during the transition.
- Phase18 lane target is `(x ~= 1.30, y = 0.35)`. Yaw tolerance is intentionally
  loose at `6 deg`; tighter values such as `2 deg` caused the robot to stand on
  plane1 and timeout because the policy would only settle near 5-6 deg yaw
  error at low speed.
- Phase21 uses a centerline/yaw dynamic command rather than raw `[1, 0, 0]`.
  It walks toward plane4 while pulling `x` toward `3.10` and yaw toward 90 deg.
  This was added because raw forward walking drifted to `x > 3.5` near plane4
  and fell off the side.

RobotLab profile values that matter most:

```python
after_block1_turn_vx = 0.0
after_block1_turn_speed = 5.0
after_block1_turn_tolerance = 1.0
after_block1_exit_zero_wz = True

plane5_goal_offset = 0.45
plane5_return_use_recorded_entry = False
plane5_return_x = 2.85
plane5_return_y = -2.10
plane5_return_x_tolerance = 0.05
plane5_return_y_tolerance = 0.04

ground_turn_after_descend = True
ground_turn_x = 0.3
ground_block1_center_x = 0.10
ground_block1_center_y = 1.10
ground_block1_goal_offset = 0.05

ground_after_block1_turn_vx = -0.06
ground_after_block1_turn_speed = 5.0
ground_after_block1_plane1_goal_offset = 0.35
ground_after_block1_plane1_extra_offset = 0.20
ground_turn_teleport_block3 = True

plane1_to_plane3_lane_x = 1.30
plane1_to_plane3_lane_y = 0.35
plane1_to_plane3_lane_yaw_tolerance = 6.0

plane3_turn_yaw_deg = 90.0
plane3_turn_speed = 5.0
plane4_centerline_x = 3.10
plane4_yaw_deg = 90.0
plane4_lateral_kp = 1.0
plane4_lateral_limit = 0.35
plane4_yaw_kp = 0.90
plane4_wz_limit = 0.60
plane4_final_drive_speed = 0.60
plane4_final_drive_time = 0.35
```

### Policy-quality conclusion

The RobotLab policy is more usable than the previous local policies for this
scripted path, but it is still extremely parameter-sensitive:

- Small changes to friction, teleport height, yaw tolerance, or phase-trigger
  position can break the demo.
- The policy can climb many platforms, but only when command timing, contact
  phase, and body placement land inside a narrow basin.
- It should not be presented as evidence of robust real-world locomotion or
  reliable planner execution under perturbations.
- For paper-quality robustness claims, this sequence should be treated as a
  qualitative visualization unless backed by a policy trained/evaluated on the
  actual movable-block/platform distribution with randomized friction, mass,
  phase, contact parameters, and pose perturbations.

Practical next step if continuing training: do not keep doing hand-only
parameter tuning. Add sequence-specific curriculum or distillation/behavior
preservation, then evaluate perturbation sweeps before claiming robustness.

## H=1 Physics Validation Complete (2026-07-15)

The final H=1 MuJoCo experiment is documented in
`H1_PHYSICS_VALIDATION.md`. Tables, Wilson confidence intervals, plots, data
provenance, and retained-file rules are all recorded there. The reproducible
analysis entry point is `diagnostics/analyze_h1_experiments.py`.

### Final runner, scene, and policy

- Runner: `h1_physics_runner.py`
- XML: `go2_rl_gym/resources/robots/go2/h1_step_bridge.xml`
- Policy: `go2_moe_cts_v3.3_185k_0.6828_robotlab.pt`
- Goal: climb the movable 9cm block, then reach the 18cm fixed platform.
- Nominal block: `0.8m x 0.8m x 0.09m`, mass `m0=5kg`.
- Nominal physics: global sliding friction `0.8`, block center y `-0.40`.
- Every final batch used `N=30`, base seed `0`, and `--no-viewer`.
- Do not use `block-y=-0.50` for nominal tests. It creates a 10cm gap and
  previously contaminated the friction sweep.
- The runner's CLI default friction is still `3.0`; final experiment commands
  explicitly pass `--friction 0.8`. Continue using an explicit value.

Artifact hashes for the completed H=1 run:

```text
h1_physics_runner.py:
  E7B4437EEB92F7FCB3105537104D74C3710CA0B0280786A42C58AA818731DFEA
h1_step_bridge.xml:
  06EEA27D05B53345358A1C826805212429E1C504C6B8F36B7F165023C6ECD8E2
go2_moe_cts_v3.3_185k_0.6828_robotlab.pt:
  1DB9AD031971605260E94697B7E286C9C9E1991513B9AB19D67711450F6E2B96
```

The trials were run locally from Windows PowerShell under
`C:\Washu25-26\summer_mujoco_sim` on 2026-07-15. All retained data used one
unchanged Python/MuJoCo/controller/policy environment. Exact Python, MuJoCo,
NumPy, and PyTorch versions were not captured at run time. Treat this as an H=1
provenance limitation and capture a version snapshot before H=6.

### Final outcome semantics

Keep physical goal success and continuation-ready success separate.

- Physical platform success requires a 0.35s platform hold, base height at
  least 0.40m, base edge margin at least 0.12m, roll/pitch within 30 deg, and
  all four legs registering platform contact during the hold window.
- Continuation-ready success additionally requires final yaw error within
  20 deg and a stable block (translation <=5cm, tilt <=10 deg).
- `foot_entered_gap` is an independent event flag, not an automatic failure.
  A trial that recovers and satisfies every final condition remains successful.
- Primary failure mode should describe the failed terminal/dynamics condition.
  For example, the one non-usable 10cm placement trial is `bad_final_yaw` and
  also has `foot_entered_gap=True`.

`--balanced-approach-yaw` generates matched `+theta/-theta` pairs and requires
an even trial count. Use the balanced CSVs, not the earlier independently
sampled approach-yaw pilots.

### Final retained dataset

There are 19 retained CSV files / 570 trials:

- 6 `h1_friction_*_flush.csv` files;
- 3 mass files: `h1_mass_nominal05.csv`, `h1_mass_nominal.csv`, and
  `h1_mass_nominal15.csv`;
- 4 `h1_placement_xy_*.csv` files;
- 4 `h1_block_yaw_*.csv` files; and
- 2 `h1_approach_yaw_*_balanced.csv` files.

Obsolete gap-contaminated friction files, unbalanced approach-yaw pilots,
`h1_sanity.csv`, and the early `h1_xy_5cm.csv` were deleted. Do not restore or
mix those results into final tables.

Run the final audit/plot generator with a Python environment that provides
Pillow:

```bash
python diagnostics/analyze_h1_experiments.py
```

It validates 19 datasets and 570 rows, recomputes canonical failure modes from
raw flags, writes `diagnostics/h1_summary.json`, and regenerates publication
SVG/PNG figures under `diagnostics/h1_figures/`. It does not modify raw CSVs.

### H=1 result summary

- Friction `U(0.15,0.25)`: physical and continuation-ready success both
  `18/30 = 60%`; all 12 failures were `robot_fell`.
- All five friction bands from `U(0.35,0.45)` through `U(1.15,1.25)` were
  `30/30` for both metrics.
- Mass bands near `0.5m0`, `1.0m0`, and `1.5m0` were all `30/30`.
- Constrained XY placement amplitudes 2cm, 5cm, and 8cm were all `30/30`.
  The 10cm condition was physical `30/30`, continuation-ready `29/30`, with
  three gap-contact events; two of the three recovered successfully.
- Block-yaw noise at `+/-5`, `+/-10`, `+/-15`, and `+/-20 deg` was all
  `30/30`. Qualitative fixed `+/-45 deg` checks also climbed but had larger yaw
  errors; those checks are not part of the statistical dataset.
- Balanced approach-yaw `+/-5 deg` was `30/30` for both metrics.
- Balanced approach-yaw `+/-10 deg` was physical `30/30` but
  continuation-ready `23/30`. All seven failures were negative-yaw
  `bad_final_yaw` cases. Positive was `15/15`; negative was `8/15`.
- The observed negative approach-yaw transition lay between `-6.37 deg`
  (pass) and `-7.29 deg` (fail).

Scientific interpretation:

1. The low-friction failures demonstrate that geometric feasibility does not
   imply physical executability.
2. Approach-yaw failures demonstrate policy fragility: the robot physically
   reaches the waypoint but leaves a terminal state unsuitable for the next
   action.
3. Mass and block-yaw perturbations had no detected effect in the tested H=1
   ranges; do not enlarge ranges merely to manufacture failures.
4. Gap contact must be reported separately from task failure because recovery
   is possible.

### Stop before H=6 statistical runs

H=1 data collection is complete. Do not add more H=1 sweeps unless the paper
authors change the protocol. Before running the Figure 5/H=6 sequence, agree
with the authors on trial count, selected perturbations, sequence-level success,
first-causal-failure labeling, per-use teleport noise, and the environment
snapshot to archive.

## H=1 Redesigned Hard-Platform Experiment (2026-08-13)

This section supersedes the older 18cm H=1 result summary above. The H=1 study
was redesigned after mentor feedback to include higher platforms, matched
no-block controls, smaller and lighter blocks, the original noise variables,
and clear failure cases. Data collection is complete with 3,981 retained
trials.

Use the final report as the entry point for the experiment design, metrics,
tables, interpretation, exclusions, and data provenance:

```text
outputs/h1_experiment_report_2026-08-10/H1_Movable_Bridge_Experiment_Report_Simplified.docx
```

Current headline result: for the hardest 30cm platform, matched final-stable
success was `2/30` without a block and `27/30` with a `0.6m x 0.6m`, `5kg`,
15cm-high movable block. The selected platform heights are 27cm, 29cm, and
30cm; the block top is half the platform height.

Important interpretation boundaries:

- The primary final metric is `F` (continuation success plus final block shift
  `<=5cm` and final block tilt `<=10deg`). The old `U` metric is not used for
  final conclusions.
- The 2,520-trial, 84-configuration main sweep stores exact `P` and reconstructed
  `C`, but not final block tilt, so exact `F` cannot be recovered for that sweep.
- All 90 `friction_020` trials are excluded from physical claims. At least one
  replay showed severe numerical contact instability, while the original batch
  lacks enough diagnostics to classify every trial reliably. Retain this group
  only as a simulator stress test.
- The 21 contact-audit trials are selected diagnostics, not a population success
  rate. Interrupted `.partial` files are not retained results.
- No further H=1 sweeps are currently required. Use
  `h1_replay_campaign_trial.py` for viewer replays of recorded trials.

## H=5 15cm / 0.4m Nominal Sequence Complete (2026-08-19)

The reviewer-facing capacity-one H=5 sequence now completes once end-to-end
with 15cm graph-unit height and 0.4m movable-block footprints. This is the
active 0.4m demo; the previously successful 0.6m files remain separate and
must not be overwritten.

Active artifacts:

- Sequence: `sequence_h5_reviewer_single_carry_04m.py`
- Scene: `go2_rl_gym/resources/robots/go2/arena_h5_reviewer_15cm_04m.xml`
- Launcher: `run_h5_reviewer_04m.ps1`
- Policy: `go2_moe_cts_v3.3_185k_0.6828_robotlab.pt`
- Pre-optimization successful snapshot:
  `archive/2026-08-19-04m-success/`
- Phase-4/Phase-9 optimization checkpoint:
  `archive/2026-08-19-04m-phase4-phase9-success/`

Run from the repository root:

```powershell
.\run_h5_reviewer_04m.ps1
.\run_h5_reviewer_04m.ps1 --no-viewer
```

### Frozen nominal geometry and physics

- Graph unit: `0.15m`; the fixed levels remain 0.30, 0.45, 0.60, and
  0.75m above the ground where required by the graph.
- `block1` and `block2`: `0.4m x 0.4m x 0.15m`, mass `5kg`.
- `block3`: `0.4m x 0.4m x 0.30m`, mass `10kg`.
- All six bridge seams are geometrically flush in the 0.4m XML.
- Policy angular-velocity observation frame: `raw`.
- Current tuned demo physics: sliding friction `3.0`, scope `arena`.
  This is not the H=1 global-friction protocol and must not be described as
  the same physics condition.

### Key 0.4m route tuning

- The first blue bridge approach waypoint is `(0.90, -1.50)`. The extra 20cm
  straight run-up changes the edge-contact gait phase and makes Phase 4 much
  cleaner without changing block or platform geometry.
- The first orange bridge uses a ground run-up at `(-1.22, -2.00)`. The robot
  aligns east on the ground and does not turn on the 0.4m free body.
- Phase 9 uses a constant body command `[1.0, 0.0, 0.0]`. The former dynamic
  centerline correction caused large yaw/lateral excursions on the narrow blue
  block; the fixed command crossed it more cleanly.
- The final orange bridge retains the tested west run-up near
  `(-1.65, 1.15)` and crosses continuously at 0.9m/s.
- The plane3 approach lane is `(1.30, 0.45)`, which leaves enough clearance
  for the final block3 placement after the plane3 turn.
- Keep the small Phase-5 return-yaw alignment and transition. Removing it made
  the later orange/blue bridge contact phase fail even though the deletion
  looked locally redundant.

### Verified nominal run

The final headless regression returned exit code 0 and printed:

```text
SEQUENCE COMPLETE
final t=67.59s, pos=(3.18, 2.14, 1.05), rpy=(0.3, 0.7, 61.6) deg
verified placements: 5/5
verified carry occupancy: 0/1 (capacity-one invariant satisfied)
```

Selected block-motion snapshots from that deterministic run:

- Phase 4, blue block2: XY shift `0.002m`.
- Phase 8, orange block1: XY shift `0.005m`.
- Phase 9, blue block2 reuse: XY shift `0.006m`.
- Phase 17, orange block1 reuse: XY shift `0.026m`.

This is one tuned nominal execution, not a success-rate or robustness result.
Do not report `1/1` as evidence of reliable H=5 execution. The current phase
gates and console audits are sufficient for the video/demo, but a statistical
sweep first requires structured per-trial output and a frozen success protocol.

### Reproducibility snapshot

```text
Python: 3.13.0
MuJoCo: 3.9.0
NumPy: 2.4.5
PyTorch: 2.12.1+cpu

sequence_h5_reviewer_single_carry_04m.py:
  1B181E8C5197277BD72ED2A97823E92B798B59E52E75ABFD37F563A433AD17DB
arena_h5_reviewer_15cm_04m.xml:
  E0886645CB4429B4AFF1EA7DD199DDF4D8B806A0687DF8ED349C3F65AB71428A
run_h5_reviewer_04m.ps1:
  A27E3466AC28B93ACEC9CE19BD258936390418726CB4F65F3054F771C22BABEA
go2_moe_cts_v3.3_185k_0.6828_robotlab.pt:
  1DB9AD031971605260E94697B7E286C9C9E1991513B9AB19D67711450F6E2B96
```

### Before a 15/30cm parameter sweep

1. Freeze the active files and define sequence success before collecting data:
   `SEQUENCE COMPLETE`, all five task placements, no fall/timeout, capacity
   never above one, and final plane4 arrival. Record per-use block shift/tilt
   as secondary diagnostics unless the authors explicitly add them to the
   pass/fail definition.
2. Add one CSV/JSON row per trial with the seed, actual perturbations, first
   causal failure phase, final robot pose, and per-use block shift/tilt. Do not
   infer a sweep from console text alone.
3. Run a small cold-start determinism check, then use `N=30` paired seeds for
   each randomized condition. Keep tuning seeds separate from locked evaluation
   seeds.
4. Keep height fixed at 15/30cm and sweep one family at a time first: placement
   XY/yaw noise, approach yaw, and friction. Treat 0.4m versus 0.6m footprint as
   a separate geometry factor. Mass is lower priority because H=1 showed little
   sensitivity in the tested range.
5. After the one-factor sweeps, select only a nominal/mild/hard combined set;
   do not launch a full factorial across five placements. Apply independent
   per-placement perturbations and report the first failed bridge/action.

### One-placement / one-variable attribution protocol (2026-08-24)

The active next experiment is no longer the earlier compound-placement sweep.
Each noisy condition changes exactly one counted placement and exactly one
placement variable; the other four counted placements use the original nominal
`place_free_body(..., pos, ...)` path bit-for-bit.

Active artifacts:

- Runner: `h5_placement_attribution_04m.py`
- Tests: `tests/test_h5_placement_attribution_04m.py`
- Launcher: `run_h5_placement_attribution_04m.ps1`
- Default output: `diagnostics/h5_placement_attribution_04m_2026-08-24/`

The 13 noisy cells are:

- Placements 1--4: lateral `U(-2cm,+2cm)`, downstream gap `U(0,2cm)`,
  or block yaw `U(-5deg,+5deg)`, one variable at a time.
- Placement 5: lateral `U(-2cm,+2cm)` only. Its 0.4m block exactly fills a
  two-sided 0.4m gap, so nonzero longitudinal gap or yaw is not geometrically
  admissible without opening one seam or penetrating the other platform.
- No robot-motion, Z, mass, or friction noise is active in this attribution
  experiment. The tuned nominal friction remains `3.0`, scope `arena`.

For a fixed trial index, the same normalized draw for a given variable is
reused across placement cells. This makes placement sensitivity comparisons
paired. A yaw-only draw still requires a deterministic upstream center shift
based on the rotated square half-extent to prevent initial platform
penetration; that shift is logged separately and is not a second sampled
variable.

The formal default schedule is 5 nominal gate runs plus `13 x 30` noisy runs,
395 total. It completed on 2026-08-24. The launcher defaults to this
`attribution_mild` schedule and does not expose the old compound suites.

A 14-trial wiring smoke (one nominal plus one trial per noisy cell) completed:

- nominal passed;
- all 13 active perturbations were reached and executed;
- 12 noisy trajectories timed out after exposure and one (`P4 yaw`) completed;
- there were no unexpected exceptions, placement rejections, or initial
  platform penetrations;
- all 57 inactive placement events were exactly nominal.

This smoke is only an injection/provenance check. Its seed-0 draws were about
`+0.55cm` lateral, `+0.54cm` gap, and `-4.59deg` yaw, not the full endpoints of
the allowed ranges. Do not report `1/13`, the single P4-yaw pass, or the phase
counts as success rates. The many failures are plausible for the 0.4m route and
must be retained rather than tuned away, but formal sensitivity comparisons
still require the planned repetitions.

The runner distinguishes pre-exposure failure, placement rejection, and
post-exposure failure. Its resume ledger writes placement/audit details first
and the trial row last as the commit marker; orphaned uncommitted details are
removed on resume, and every committed trial must have exactly five placement
rows.

The earlier compound pilot remains frozen at
`diagnostics/h5_placement_sweep_04m_2026-08-24/` with 48 trials (5 nominal,
30 placement-2cm, and 13 placement-5cm). Its manifest records runner SHA-256
`DF301621930FEBCCAE2F254C362F712B852F4BCE8D97F64D6CD9A1183F8BD812`,
which is not the current source hash. Do not edit that manifest or combine its
rows with the attribution campaign; `PAUSED_README.md` marks the directory as
immutable.

Current attribution artifact hashes:

```text
h5_placement_attribution_04m.py:
  DFF0B995FC6C145584897EF3B07E5C0C910BCD9181738BF0062BA9FF0EFA0D8C
tests/test_h5_placement_attribution_04m.py:
  2726A999034656C6BFE01CE344C01C6EE14078D4B16A4758D7DA7C0C8638E107
run_h5_placement_attribution_04m.ps1:
  12D1790775DEC9A8E539D4B45DBA6CE24AB69EBAC6FE925BD9B964C3EFE17AB1
```

Fifteen combined compound/attribution unit tests pass. A final current-runner
nominal execution and immediate `--resume` check both exited zero; the resume
run added no duplicate trial.

### Formal one-factor attribution result (completed 2026-08-24)

The locked formal output is
`diagnostics/h5_placement_attribution_04m_2026-08-24/`. Its protocol is
`H5_04m_single_placement_single_variable_attribution_v1`, protocol hash
`406052247383EE1C8E910CE590A7CD84BA60340737A3428037E777735555C170`.

Integrity checks passed:

- 395 unique trials, 1,975 placement-ledger rows, 1,494 motion-audit rows,
  and 395 nonempty per-trial logs;
- every trial has exactly placement indices `{1,2,3,4,5}`;
- all 390 noisy trials reached and executed their designated perturbation;
- zero pre-exposure failures, active-placement rejections, substantive initial
  penetrations, or unexpected exceptions;
- the five nominal trials were bit-identical in simulation time and final
  state and all completed;
- the frozen sequence, arena, policy, and runner hashes in the manifest match
  the current files; and
- the combined compound/attribution test suite still passes 15/15 after the
  campaign.

The formal end-to-end sequence-success results are:

| Active perturbation | Success | Wilson 95% CI |
|---|---:|---:|
| nominal | 5/5 (100.0%) | [56.6%, 100.0%] |
| P1 lateral `+/-2cm` | 0/30 | [0.0%, 11.4%] |
| P1 gap `0--2cm` | 0/30 | [0.0%, 11.4%] |
| P1 yaw `+/-5deg` | 0/30 | [0.0%, 11.4%] |
| P2 lateral `+/-2cm` | 1/30 (3.3%) | [0.6%, 16.7%] |
| P2 gap `0--2cm` | 1/30 (3.3%) | [0.6%, 16.7%] |
| P2 yaw `+/-5deg` | 0/30 | [0.0%, 11.4%] |
| P3 lateral `+/-2cm` | 0/30 | [0.0%, 11.4%] |
| P3 gap `0--2cm` | 0/30 | [0.0%, 11.4%] |
| P3 yaw `+/-5deg` | 0/30 | [0.0%, 11.4%] |
| P4 lateral `+/-2cm` | 5/30 (16.7%) | [7.3%, 33.6%] |
| P4 gap `0--2cm` | 3/30 (10.0%) | [3.5%, 25.6%] |
| P4 yaw `+/-5deg` | 6/30 (20.0%) | [9.5%, 37.3%] |
| P5 lateral `+/-2cm` | 14/30 (46.7%) | [30.2%, 63.9%] |

The pooled noisy count is 30/390 only as bookkeeping. Do not report it as one
success probability: the 13 cells intervene at different placements and use
different variables, and earlier perturbations have a longer downstream
horizon over which to change the gait/contact state.

As a secondary diagnostic, the script gate immediately downstream of the
active bridge was reached in the following numbers of trials (this does not
replace the end-to-end success definition):

| Placement | lateral | gap | yaw |
|---|---:|---:|---:|
| P1 | 28/30 | 20/30 | 27/30 |
| P2 | 26/30 | 23/30 | 23/30 |
| P3 | 10/30 | 0/30 | 6/30 |
| P4 | 26/30 | 20/30 | 26/30 |
| P5 | 14/30 | not admissible | not admissible |

This distinction is essential. For example, all P1 cells have 0/30 final
sequence success even though most trajectories crossed the perturbed first
bridge. By contrast, all 30 P3-gap trials first failed locally in Phase 9, and
all 16 P5-lateral failures occurred locally in Phase 21.

The common-random-number pairing was exact for all 90 eligible
`(variable, trial)` groups. Actual sampled ranges were lateral
`[-1.7998,+1.8240]cm`, gap `[0.000624,1.974554]cm`, and yaw
`[-4.5903,+4.7624]deg`. Outcomes did not show a smooth magnitude threshold:

- for the same 30 lateral draws, P4 and P5 both succeeded on five, only P5
  succeeded on nine, and both failed on 16; no draw succeeded only at P4;
- P4 gap successes occurred at `0.5736`, `1.0126`, and `1.4348cm`, while the
  approximately `6.24um` minimum gap failed at every eligible placement; and
- P4 yaw succeeded at values ranging from `-4.5903deg` to `+2.6571deg` while
  many smaller-magnitude draws failed.

Therefore this campaign supports severe, placement-specific end-to-end
brittleness and a narrow contact/gait-phase basin. It does **not** identify a
simple universal displacement, gap, or yaw tolerance. Yaw results include the
deterministic upstream center shift required to avoid rotated-box penetration,
so they are yaw-plus-required-clearance effects rather than fixed-center yaw.

Safety diagnostics retained as failures rather than discarded data:

- 22 trajectories, after the active perturbation had executed, reached a
  later nominal P3 placement with the robot still overlapping its target
  footprint (21 rejected before appearance; one appeared, contacted the robot,
  and was immediately rolled back);
- seven P1 trials could not park source block1 in Phase 5 because it was still
  touching the robot; and
- seven of 395 trials emitted a MuJoCo huge-control warning while the robot was
  already capsized or actively overturning. All seven ledgers remained finite
  and are classified as post-exposure failures, not initialization failures.

The earlier 48-trial compound pilot remains unchanged and must not be merged
with these formal results.

## Final Viewer Replay and GitHub Publication Snapshot (2026-08-28)

The exact formal-trial viewer replay path is now:

- `h5_replay_attribution_trial_04m.py`
- `run_h5_replay_04m.ps1`
- `H5_04M_VIEWER_REPLAY_COMMANDS.md`

The replay tool reads the frozen `campaign_manifest.json`, `trials.csv`, and
`placements.csv`, verifies the sequence/arena/policy/runner hashes, rebuilds
the exact sampled placement to `1e-12`, and checks that the replayed success
state and first failure phase match the formal ledger. It does not write to the
formal result directory. The Windows launcher intentionally uses the working
Python 3.13 installation under `%LOCALAPPDATA%`; the repository `.venv` does
not contain the required PyTorch installation.

Representative checked replays include:

- nominal trial 0: full 5/5 success;
- `p3_gap_02cm`, trial 4: local Phase 9 failure with a 1.0227 cm gap;
- `p2_yaw_05deg`, trial 14: P2/P3/P4 pass, placement 5/5 occurs, and the
  trajectory later fails at the final Phase 21 bridge; and
- `p1_lateral_02cm`, trial 5: the perturbed P1 bridge passes and the trajectory
  does not fail until Phase 19.

The project publication repository is **not** any of the three upstream nested
repositories in the working tree. The dedicated publication checkout is:

```text
C:\Washu25-26\summer_mujoco_sim_publish
https://github.com/raymond-feng26/mojuco_sim_for_MITF.git
```

The GitHub repository name intentionally retains its existing `mojuco` spelling.
Its previous and only publication commit before this update was `e14a6ea`
(`Initial Go2 MuJoCo simulation demo`, 2026-07-07). The top-level working tree
and the nested `go2_rl_gym` and `unitree_rl_mjlab` repositories still point to
third-party upstream remotes and must never be used as the publication push
target.

The 2026-08-28 publication update is a curated reproducibility snapshot. It
includes the final 0.4 m single-carry sequence and arena, the H=1 validation
documents, the H=5 report, the one-placement/one-variable runner and tests,
the exact viewer replay tools, and the compact formal CSV/JSON result ledger.
It does not include the stopped 48-trial compound pilot, temporary tuning
scripts, cache files, or the 395 verbose per-trial console logs. The formal
manifest and final CSV files remain sufficient for the exact viewer replay.
