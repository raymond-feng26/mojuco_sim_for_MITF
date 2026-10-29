# Unitree Go2: Movable-Block Traversal in MuJoCo

Simulation and evaluation code for a Unitree Go2 quadruped using movable
stepping blocks to connect otherwise disconnected platform levels. The repository
covers a **single-block validation study (H=1)** and a **five-placement
reconfiguration sequence (H=5)** driven by a pretrained RobotLab locomotion policy.

Developed by **Raymond Feng** as part of robotics research at **WashU**.

## Frozen MPC controller (September 2026)

The H=1 and H=5 MPC implementation used for the September experiments is now
available. See [MPC setup and execution](mpc_release/README.md) for dependencies,
commands, source hashes, and upstream attribution. The policy-based studies
described below remain historical results.

## My contributions

- **Simulation integration:** connected a pretrained locomotion policy to
  MuJoCo execution, including observation handling, robot control, and task scenes.
- **Sequence execution:** built the five-placement orchestration with block reuse,
  a capacity-one logical carry state, and phase-by-phase completion checks.
- **Evaluation and replay:** built randomized experiment runners, failure
  diagnostics, and tools to reconstruct recorded trials from frozen manifests
  and verify replay outcomes.

The locomotion policy and robot assets come from upstream projects; the focus
here is execution integration and experimental evaluation.

## Results at a glance

| Study | Scope | Selected finding |
|---|---|---|
| **H=1: single-block validation** | **3,981 retained trials** across the study | On the hardest **30 cm** platform, matched final-stable success was **2/30 (6.7%) without a block** and **27/30 (90.0%) with a block**. |
| **H=5: placement-error attribution** | A separate **395-trial** campaign | The exact nominal sequence passed **5/5** trials; perturbing one placement exposed downstream failures even when the local bridge was crossed. |

The H=1 comparison uses a `0.6 m x 0.6 m`, 5 kg, 15 cm-high block.
Final-stable success requires continuation success plus final block shift
`<=5 cm` and tilt `<=10 deg`. This is a matched-condition result, not a
success rate over all 3,981 trials. See the
[final H=1 report](H1_Movable_Bridge_Experiment_Report_Simplified.docx) for metric
definitions, exclusions, and data provenance. The H=5 campaign uses different
geometry and is reported separately below.

## Start here

- **Run a demonstration:** [nominal five-placement sequence](#run-the-nominal-04-m-sequence).
- **Inspect the evidence:** [H=1 final report](H1_Movable_Bridge_Experiment_Report_Simplified.docx)
  and [H=5 placement-noise report](H5_04m_Placement_Noise_Experiment_Report_Simplified.docx).
- **Reproduce a recorded outcome:** [viewer replay instructions](#replay-formal-trials-in-the-viewer)
  and [representative replay commands](H5_04M_VIEWER_REPLAY_COMMANDS.md).

## Five-placement demonstration

Three movable blocks are reused across five counted task placements.

The current final demonstration uses:

- a 15 cm graph-height unit;
- two `0.4 m x 0.4 m x 0.15 m`, 5 kg stepping blocks;
- one `0.4 m x 0.4 m x 0.30 m`, 10 kg double-height block;
- the RobotLab Go2 TorchScript policy;
- five counted task placements, labeled P1 through P5; and
- a capacity-one logical carry state.

Pickup and placement are represented by instantaneous free-body relocation
during a viewer pause. The robot walks to the source and destination, but this
demo does not model grasping, payload inertia, or physical manipulation.

## The Five Counted Placements

| Label | Block and destination | Immediate goal |
|---|---|---|
| P1 | Blue 15 cm block placed between the ground and plane1 | Reach plane1 |
| P2 | Orange 15 cm block placed between the ground and plane2 | Reach plane2 |
| P3 | Blue block reused on plane2 before plane5 | Reach plane5 |
| P4 | Orange block reused between the ground and plane1 | Reach plane1 from the opposite side |
| P5 | Magenta 30 cm block placed between plane3 and plane4 | Reach plane4 |

P1--P5 are five task placements, not five different blocks. Temporary visible
storage and pickup events are not counted as task placements.

## Requirements

The MuJoCo execution path requires Python and these packages:

```text
mujoco
numpy
torch
```

The checked Windows launchers use:

```text
%LOCALAPPDATA%\Programs\Python\Python313\python.exe
```

The repository `.venv` is not the validated runtime and may not contain
PyTorch.

## Run the Nominal 0.4 m Sequence

From the repository root in PowerShell:

```powershell
.\run_h5_reviewer_04m.ps1
```

The platform-independent equivalent is:

```bash
python sequence_h5_reviewer_single_carry_04m.py
```

A successful run reaches Phase 21 and prints:

```text
SEQUENCE COMPLETE
verified placements: 5/5
carry occupancy: EMPTY (0/1)
```

The nominal sequence uses the tuned demo setting `friction=3.0` with
`friction-scope=arena`. It is not a replication of the H=1 global-friction
protocol.

## Placement-Error Attribution Experiment

The completed experiment changes exactly one variable at exactly one counted
placement. Every other placement follows the frozen nominal code path.

| Condition family | Range | Placements | Trials per cell |
|---|---:|---|---:|
| Lateral position | `U(-2 cm, +2 cm)` | P1--P5 | 30 |
| Gap before the next platform | `U(0, 2 cm)` | P1--P4 | 30 |
| Block yaw | `U(-5 deg, +5 deg)` | P1--P4 | 30 |
| Exact nominal control | no placement error | all exact | 5 total |

P5 uses lateral error only. Its 0.4 m block exactly fills a two-sided 0.4 m
gap, so a forward gap or nonzero yaw is not a valid non-penetrating placement.
The full campaign contains 395 trials.

### Full-sequence results

| Tested placement | Lateral | Gap | Yaw |
|---|---:|---:|---:|
| P1 | 0/30 | 0/30 | 0/30 |
| P2 | 1/30 | 1/30 | 0/30 |
| P3 | 0/30 | 0/30 | 0/30 |
| P4 | 5/30 | 3/30 | 6/30 |
| P5 | 14/30 | not admissible | not admissible |

The exact nominal sequence passed 5/5 trials.

### Local bridge results

The local bridge gate records whether the robot reached the fixed platform
immediately after the tested placement. It is a phase-completion diagnostic,
not a separate hold-time or final-stability test.

| Tested placement | Lateral | Gap | Yaw |
|---|---:|---:|---:|
| P1 | 28/30 | 20/30 | 27/30 |
| P2 | 26/30 | 23/30 | 23/30 |
| P3 | 10/30 | 0/30 | 6/30 |
| P4 | 26/30 | 20/30 | 26/30 |
| P5 | 14/30 | not admissible | not admissible |

This distinction is important. A placement can pass its local bridge and still
change the later robot pose, heading, or gait/contact state enough to cause a
downstream failure. The results do not define one universal tolerance for
lateral error, gap, or yaw.

Run the frozen campaign runner only when a new output directory is intended:

```powershell
.\run_h5_placement_attribution_04m.ps1 --dry-run
```

The formal result files are under:

```text
diagnostics/h5_placement_attribution_04m_2026-08-24/
```

## Replay Formal Trials in the Viewer

The replay tool reads the formal manifest and CSV files, verifies the frozen
sequence, arena, policy, runner hashes, reconstructs the exact placement, and
writes nothing to the formal result directory.

Nominal success:

```powershell
.\run_h5_replay_04m.ps1 --condition-id nominal --trial-index 0
```

P3 gap failure:

```powershell
.\run_h5_replay_04m.ps1 --condition-id p3_gap_02cm --trial-index 4 --show-contacts
```

P2 yaw passes its local bridge and fails at the final bridge:

```powershell
.\run_h5_replay_04m.ps1 --condition-id p2_yaw_05deg --trial-index 14
```

See `H5_04M_VIEWER_REPLAY_COMMANDS.md` for more representative success and
failure cases.

## Main Files

| File | Purpose |
|---|---|
| `sequence_h5_reviewer_single_carry_04m.py` | Frozen nominal five-placement sequence |
| `go2_rl_gym/resources/robots/go2/arena_h5_reviewer_15cm_04m.xml` | Final 0.4 m arena |
| `go2_rl_gym/Go2RLController.py` | TorchScript policy and PD controller |
| `h5_placement_attribution_04m.py` | One-placement, one-variable experiment runner |
| `h5_replay_attribution_trial_04m.py` | Exact formal-trial viewer replay |
| `H5_04m_Placement_Noise_Experiment_Report_Simplified.docx` | Plain-English experiment report |
| `H1_Movable_Bridge_Experiment_Report_Simplified.docx` | H=1 experiment report |
| `H1_PHYSICS_VALIDATION.md` | H=1 physical validation and limits |
| `AGENTS.md` | Detailed development log and experiment decisions |

The older `sequence.py` and 0.6 m files are retained as historical baselines.

## Interpretation Limits

- The successful nominal trajectory is a tuned qualitative execution, not a
  reliability estimate by itself.
- The 13 noisy cells are separate interventions and must not be pooled into one
  universal placement-noise success probability.
- H=1 independently supports a local 15 cm to 30 cm transition with a 0.6 m,
  5 kg block. It does not establish the reliability of this full 0.4 m H=5
  route.
- The carry state is symbolic. The robot does not physically grasp or bear the
  mass of a carried block.
- This work evaluates the locomotion execution of a specified placement
  sequence. It does not, by itself, prove that the five actions were generated
  online by a planner.

## Third-Party Components

The repository includes code and assets derived from the upstream Go2 RL,
Unitree, MuJoCo Menagerie, and RobotLab projects. Their original licenses and
notices are retained in the corresponding directories. Model checkpoints may
have separate upstream terms; review those terms before redistribution.
