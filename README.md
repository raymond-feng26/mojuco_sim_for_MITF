# Unitree Go2: Movable-Block Traversal in MuJoCo

Simulation and evaluation code for a Unitree Go2 quadruped using movable
stepping blocks to connect otherwise disconnected platform levels. The current
release provides frozen MPC execution interfaces for single-placement (H=1)
and five-placement (H=5) tasks, alongside earlier policy-based experiments.
**H denotes counted task placements, not the MPC prediction horizon.**

Developed by **Raymond Feng** as part of robotics research at **WashU**.

## Current release: MPC execution

The September 2026 implementation adapts the open-source
[go2-convex-mpc](https://github.com/elijah-waichong-chan/go2-convex-mpc)
controller for movable-block traversal. The upstream controller provides
convex contact-force optimization and the underlying locomotion control stack;
its source and MIT license are preserved.

### My contributions

- **Terrain adaptation:** adjusted foothold targets, swing trajectories, and
  body references using known simulation geometry.
- **Contact-aware execution:** added contact-gated support transitions,
  touchdown retargeting, and current-step actuator torque constraints in
  selected contact phases.
- **Task execution and evaluation:** integrated H=1 and H=5 execution,
  abstract block transfers, physical-parameter perturbations, failure
  diagnostics, and solver/contact/trajectory logging.
- **Reproducibility:** published frozen controller interfaces, example inputs,
  dependency hashes, and source verification; retained the earlier RL
  experiment reports and replay tools.

## Start here

- **Run the MPC release:** [environment, source verification, and H=1/H=5 examples](mpc_release/README.md).
- **Inspect the historical RL evidence:** [H=1 report](H1_Movable_Bridge_Experiment_Report_Simplified.docx)
  and [H=5 report](H5_04m_Placement_Noise_Experiment_Report_Simplified.docx).
- **Reproduce the historical RL sequence:** [nominal run](#run-the-nominal-04-m-sequence)
  or [recorded-trial replay](#replay-formal-trials-in-the-viewer).

## Historical RL-based studies

The results below use the earlier pretrained RobotLab locomotion policy.
They are retained for provenance and reproduction; they are not MPC results.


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

## Historical RL five-placement demonstration

Three movable blocks are reused across five counted task placements.

The frozen August 2026 RL demonstration uses:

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

The historical RL execution path below requires Python and these packages.
For the MPC environment, use [the release instructions](mpc_release/README.md).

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

| File or directory | Purpose |
|---|---|
| `mpc_release/README.md` | Current MPC setup, examples, and attribution |
| `mpc_release/run.py` | Single-case H=1 / H=5 MPC entry point |
| `mpc_release/verify.py` | Frozen runtime and model hash verification |
| `experiments/mpc_h5_sampling/` | Five-placement MPC execution and evaluation |
| `experiments/mpc_h1_retest/` | H=1 MPC adaptation and measurement |
| `experiments/go2_convex_mpc_upstream/` | Vendored upstream MPC source, models, and license |
| `sequence_h5_reviewer_single_carry_04m.py` | Historical RL nominal five-placement sequence |
| `go2_rl_gym/resources/robots/go2/arena_h5_reviewer_15cm_04m.xml` | Historical RL 0.4 m arena |
| `go2_rl_gym/Go2RLController.py` | Historical TorchScript policy and PD controller |
| `h5_placement_attribution_04m.py` | Historical RL placement-error campaign |
| `h5_replay_attribution_trial_04m.py` | Historical RL formal-trial replay |
| `H5_04m_Placement_Noise_Experiment_Report_Simplified.docx` | Historical RL H=5 report |
| `H1_Movable_Bridge_Experiment_Report_Simplified.docx` | Historical RL H=1 report |
| `H1_PHYSICS_VALIDATION.md` | Historical RL H=1 validation and limits |
| `AGENTS.md` | Development log through the August publication snapshot |

The older `sequence.py` and 0.6 m files are retained as historical baselines.

## Interpretation Limits

- The 3,981-trial H=1 study and 395-trial H=5 campaign above are historical
  RL-based results. They do not establish MPC performance or robustness.
  The tuned nominal RL trajectory is not a broad reliability estimate.
- The 13 noisy RL cells are separate interventions and must not be pooled
  into one universal placement-noise success probability.
- The historical H=1 result supports a local 15 cm to 30 cm transition
  with a 0.6 m, 5 kg block. It does not establish reliability of the full
  0.4 m H=5 route.
- The MPC release preserves existing controller code and example inputs.
  Its examples were not selected as successful demonstrations, and the
  release does not include the full historical MPC trial archives.
- MPC terrain adaptation uses known simulation geometry and state.
  These experiments do not validate perception or hardware deployment.
- Pickup and transport are abstract object transfers. The robot does not
  physically grasp blocks or bear their mass while carrying them.
- The execution interfaces follow specified placement sequences. Their
  availability does not establish online generation of those sequences
  by a planner.

## Third-Party Components

The repository includes the MIT-licensed
[go2-convex-mpc](https://github.com/elijah-waichong-chan/go2-convex-mpc)
controller and code or assets derived from the Go2 RL, Unitree, MuJoCo
Menagerie, and RobotLab projects. Original licenses and notices are retained
in their corresponding directories. See [MPC provenance](mpc_release/README.md#source-and-provenance)
for the upstream commit and the scope of local adaptations. Model checkpoints
may have separate upstream terms; review those terms before redistribution.
