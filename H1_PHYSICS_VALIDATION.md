# H=1 MuJoCo Physics Validation

## Purpose

This experiment adds a physics-based validation layer between the paper's
geometric planner simulation and the hardware proof of concept. The H=1 scene
isolates one movable stepping block and one higher fixed platform. It asks a
narrow question: when a geometrically valid one-block bridge is executed by the
Go2 locomotion policy in MuJoCo, how often is the transition physically
successful and how often does it leave a state suitable for the next action?

The experiment is intentionally separate from the planner and from the full
Figure 5 sequence. The block is teleported into the planned bridge position,
and the policy then executes the climb. This matches the intended validation
chain without requiring an integrated planning-to-control pipeline.

## Scene and execution setup

- Runner: `h1_physics_runner.py`
- MuJoCo scene: `go2_rl_gym/resources/robots/go2/h1_step_bridge.xml`
- Policy: `go2_moe_cts_v3.3_185k_0.6828_robotlab.pt`
- Goal: cross the movable block and finish on the fixed platform
- Movable block: `0.8 m x 0.8 m x 0.09 m`
- Nominal block center: `(0.0, -0.4, 0.045)`
- Nominal block mass: `m0 = 5 kg`
- Fixed platform: top height `0.18 m`
- Robot start: `(0.0, -2.4, 0.42)`, nominal yaw `90 deg`
- Command: constant body-forward velocity, `vx = 0.9 m/s`
- Nominal friction coefficient: `0.8`
- Trial duration: `7.0 s`
- Target hold time: `0.35 s`
- Trials per condition: `N = 30`
- Base random seed: `0`; ordinary batches use trial seeds `0` through `29`
- Execution: headless MuJoCo using `--no-viewer`

The nominal block is flush with the platform at `block-y = -0.40`. Earlier
pilot commands using `block-y = -0.50` accidentally introduced a 10 cm gap and
were excluded from the retained dataset.

### Artifact identifiers

The final H=1 results were generated with these artifacts:

| Artifact | SHA-256 |
|---|---|
| `h1_physics_runner.py` | `E7B4437EEB92F7FCB3105537104D74C3710CA0B0280786A42C58AA818731DFEA` |
| `h1_step_bridge.xml` | `06EEA27D05B53345358A1C826805212429E1C504C6B8F36B7F165023C6ECD8E2` |
| RobotLab policy | `1DB9AD031971605260E94697B7E286C9C9E1991513B9AB19D67711450F6E2B96` |

The runs were executed from Windows PowerShell in
`C:\Washu25-26\summer_mujoco_sim` on 2026-07-15. All retained runs used the
same local Python/MuJoCo installation, controller, XML, and policy. Exact
Python, MuJoCo, NumPy, and PyTorch package versions were not logged when these
runs were collected; this is a provenance limitation. Future H=6 runs should
capture them before data collection.

## Outcome definitions

Two success measures are reported because reaching one waypoint is not enough
for a multi-action sequence.

### Physical goal success

The robot must remain on the goal platform for at least `0.35 s` while:

- base height is at least `0.40 m`;
- base edge margin is at least `0.12 m`;
- absolute roll and pitch are each at most `30 deg`; and
- all four leg bodies register platform contact during the hold window.

### Continuation-ready success

Physical goal success must be achieved, and the resulting state must also pass:

- final yaw error at most `20 deg` relative to the desired continuation heading;
- final edge-margin and attitude checks;
- full four-leg support; and
- block stability: maximum translation at most `0.05 m` and maximum tilt at
  most `10 deg`.

Equivalently, the reported sequence-ready result is:

```text
physical platform success
AND abs(final yaw error) <= 20 deg
AND final edge margin >= 0.12 m
AND abs(final roll), abs(final pitch) <= 30 deg
AND all four legs represented in the platform-contact hold window
AND block translation <= 0.05 m
AND block tilt <= 10 deg
```

The four-leg condition is accumulated across the `0.35 s` hold window. It does
not require all four feet to be simultaneously in contact in a single frame,
which would incorrectly reject a normal walking gait.

### Gap-contact event

`foot_entered_gap` records a calf/foot contact with the floor in the gap between
the block and platform. It is an event flag, not an automatic task failure. A
trial that enters the gap, recovers, and satisfies all physical and
continuation-ready conditions remains a success. The event is still reported
because it is relevant to robustness and hardware safety.

### Failure modes

The retained primary failure modes are:

- `robot_fell`;
- `block_slid` or `block_tipped`;
- `partial_support`;
- `unsafe_edge_margin`;
- `bad_final_attitude`;
- `bad_final_yaw`; and
- failure to climb or reach the platform.

Event flags such as `foot_entered_gap` are counted separately and may overlap a
primary failure.

## Randomization protocol

One parameter family was randomized per experiment while all other parameters
were fixed at the nominal values.

| Parameter family | Conditions | Sampling rule | Trials |
|---|---|---|---:|
| Global sliding friction | centers `0.2, 0.4, 0.6, 0.8, 1.0, 1.2` | Uniform band of width `0.10`, e.g. `U(0.15, 0.25)` | 180 |
| Block mass | `0.5m0, 1.0m0, 1.5m0` | `U(2.25,2.75)`, `U(4.5,5.5)`, `U(6.75,8.25)` kg | 90 |
| Constrained XY placement | amplitudes `2, 5, 8, 10 cm` | lateral `dx ~ U(-A,A)`; nonpenetrating gap `g ~ U(0,A)` | 120 |
| Block yaw | amplitudes `5, 10, 15, 20 deg` | `yaw ~ U(-A,A)` with collision-free y adjustment | 120 |
| Robot approach yaw | amplitudes `5, 10 deg` | 15 matched `+theta/-theta` pairs, `theta ~ U(0,A)` | 60 |

For friction sweeps, the sampled value was applied globally to every
collision-enabled geometry. Recorded block/floor/platform contact friction
matched the requested sample exactly. Values above 1 are valid MuJoCo sliding
friction coefficients; they are not probabilities.

For block-yaw noise, the runner moves the rotated block outward just enough to
avoid initial penetration into the platform. The wedge-shaped separation
created by a rotated square is therefore a physical consequence of yaw error,
not an independently injected gap.

## Results

![H=1 success-rate summary](diagnostics/h1_figures/h1_success_rate_summary.png)

All confidence intervals below are two-sided Wilson 95% intervals.

### Friction sweep

| Friction sample range | Physical success | Continuation-ready | Primary failures |
|---|---:|---:|---|
| `0.15-0.25` | 18/30, 60.0% `[42.3,75.4]` | 18/30, 60.0% `[42.3,75.4]` | 12 `robot_fell` |
| `0.35-0.45` | 30/30, 100% `[88.6,100]` | 30/30, 100% `[88.6,100]` | none |
| `0.55-0.65` | 30/30, 100% `[88.6,100]` | 30/30, 100% `[88.6,100]` | none |
| `0.75-0.85` | 30/30, 100% `[88.6,100]` | 30/30, 100% `[88.6,100]` | none |
| `0.95-1.05` | 30/30, 100% `[88.6,100]` | 30/30, 100% `[88.6,100]` | none |
| `1.15-1.25` | 30/30, 100% `[88.6,100]` | 30/30, 100% `[88.6,100]` | none |

Within the low-friction band, failed samples were concentrated at the lower
end: failures had mean friction `0.176`, while successes had mean friction
`0.223`. The observed overlap was narrow: one success occurred at `0.192`, and
one failure occurred at `0.204`. This is the clearest H=1 example that a
geometrically feasible bridge can fail under contact dynamics.

### Block-mass sweep

| Mass condition | Actual sampled range | Physical success | Continuation-ready |
|---|---:|---:|---:|
| `0.5m0` | `2.275-2.728 kg` | 30/30, 100% `[88.6,100]` | 30/30, 100% `[88.6,100]` |
| `1.0m0` | `4.550-5.456 kg` | 30/30, 100% `[88.6,100]` | 30/30, 100% `[88.6,100]` |
| `1.5m0` | `6.825-8.184 kg` | 30/30, 100% `[88.6,100]` | 30/30, 100% `[88.6,100]` |

No mass effect was detected over the realistic `0.5m0-1.5m0` range. This does
not prove mass independence outside the tested interval; it only establishes
that the selected nominal hardware-relevant range did not change H=1 success.

### Constrained XY placement noise

| Noise amplitude | Physical success | Continuation-ready | Gap-contact events |
|---|---:|---:|---:|
| `2 cm` | 30/30 | 30/30 | 0/30 |
| `5 cm` | 30/30 | 30/30 | 0/30 |
| `8 cm` | 30/30 | 30/30 | 0/30 |
| `10 cm` | 30/30, 100% `[88.6,100]` | 29/30, 96.7% `[83.3,99.4]` | 3/30 |

At `10 cm`, one trial reached the platform but ended with yaw error
`-21.91 deg`, so it was not continuation-ready. That trial also entered the gap.
Two other gap-contact trials recovered and passed all final-state checks. Thus
the primary failure count is one `bad_final_yaw`; gap contact is a separate,
non-exclusive event count of three.

### Block-yaw noise

| Block-yaw amplitude | Physical success | Continuation-ready |
|---|---:|---:|
| `+/-5 deg` | 30/30 | 30/30 |
| `+/-10 deg` | 30/30 | 30/30 |
| `+/-15 deg` | 30/30 | 30/30 |
| `+/-20 deg` | 30/30 | 30/30 |

The large square support surface made the H=1 task insensitive to block yaw in
the tested range. Additional qualitative fixed-yaw sanity checks at `+45 deg`
and `-45 deg` also reached the platform, although they produced visibly larger
terminal yaw errors. Those two qualitative checks are not included in the
statistical table.

### Robot approach-yaw noise

| Approach-yaw amplitude | Physical success | Continuation-ready | Primary failures |
|---|---:|---:|---|
| paired `+/-5 deg` | 30/30, 100% `[88.6,100]` | 30/30, 100% `[88.6,100]` | none |
| paired `+/-10 deg` | 30/30, 100% `[88.6,100]` | 23/30, 76.7% `[59.1,88.2]` | 7 `bad_final_yaw` |

The `+/-10 deg` experiment used exactly 15 positive and 15 negative samples
with matched absolute magnitudes:

| Sign | Physical success | Continuation-ready |
|---|---:|---:|
| Negative | 15/15 | 8/15 |
| Positive | 15/15 | 15/15 |

All seven continuation failures occurred for negative perturbations. A sample
at `-6.37 deg` passed, while samples at `-7.29 deg` and beyond failed. Failed
terminal yaw errors ranged from approximately `-24.8 deg` to `-32.4 deg`.

![Approach-yaw directional response](diagnostics/h1_figures/h1_approach_yaw_response.png)

This is a policy-execution asymmetry, not geometric infeasibility: every trial
physically crossed the bridge, but some terminal states were unsuitable for the
next action. It directly motivates reporting continuation-ready success in
addition to physical waypoint success.

## Main conclusions

1. **Low friction creates genuine dynamics failures.** The low-friction band
   reduced physical and continuation-ready success to `60%`, with 12 robot
   falls. The same geometry succeeded in all 150 trials from the five higher
   friction bands.
2. **Final-state quality matters for a sequence.** At paired `+/-10 deg`
   approach-yaw noise, physical success remained `100%`, but
   continuation-ready success fell to `76.7%` because of bad final yaw.
3. **The execution policy is directionally asymmetric.** All approach-yaw
   failures occurred on the negative side, even under matched positive/negative
   magnitudes.
4. **The H=1 task is tolerant to the tested block properties.** No failures
   were observed for realistic block-mass changes or block-yaw noise up to
   `+/-20 deg`.
5. **Placement error matters mainly near a large seam.** Placement noise up to
   `8 cm` caused no failures. At `10 cm`, one continuation failure and three gap
   contacts appeared, although two gap-contact trials recovered.
6. **Earlier non-monotonic friction results were a geometry artifact.** The old
   10 cm nominal gap caused foot/seam interactions. Re-running every friction
   band with flush nominal geometry removed the apparent high-friction
   degradation.

These results provide the requested physics bridge at H=1: a geometrically
valid plan is not guaranteed to execute under low friction, and a locomotion
policy may reach the immediate goal while leaving a state that breaks a longer
sequence.

## Scope and limitations

- This is an execution-layer experiment, not an integrated planner-in-the-loop
  simulation.
- The H=1 geometry cannot demonstrate long-horizon reuse, temporary placement,
  or dependency chains.
- The policy and controller are deterministic conditional on the sampled
  parameters; the reported variability is parameter randomization, not policy
  action sampling.
- The constrained placement experiment jointly varies lateral offset and a
  nonpenetrating longitudinal gap. It should not be described as isolating x
  and y effects separately.
- Block yaw was not sign-balanced, but all 120 block-yaw trials succeeded, so
  finite-sample sign imbalance did not change the binary success result.
- The `20 deg` continuation yaw threshold is an operational criterion. In the
  paired `+/-10 deg` data, successful final errors were at most `9.43 deg` and
  failed final errors were at least `24.76 deg`, leaving a clear margin around
  the threshold.
- Exact software package versions were not captured. H=6 must add an
  environment snapshot before final data collection.

## Retained raw data

The retained dataset contains 19 CSV files and 570 trials under `diagnostics/`:

- `h1_friction_*_flush.csv` (6 files)
- `h1_mass_nominal05.csv`, `h1_mass_nominal.csv`, `h1_mass_nominal15.csv`
- `h1_placement_xy_*.csv` (4 files)
- `h1_block_yaw_*.csv` (4 files)
- `h1_approach_yaw_*_balanced.csv` (2 files)

`diagnostics/analyze_h1_experiments.py` validates the retained file count and
trial count, recomputes canonical failure modes from raw flags, writes
`diagnostics/h1_summary.json`, and regenerates the figures in
`diagnostics/h1_figures/` without modifying the raw CSV files.

## Before H=6

Do not start the H=6 statistical run until the authors agree on:

- number of full-sequence trials;
- whether H=6 uses nominal physics only or a small set of selected
  perturbations;
- whether success requires every intermediate state to be continuation-ready;
- how to assign the first causal failure in a multi-step sequence;
- whether block reuse and teleport placement errors are randomized per use; and
- the exact environment snapshot and artifact hashes to archive.
