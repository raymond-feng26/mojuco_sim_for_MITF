# H=1 Physics Simulation: Experimental Design and Success Rates

## Objective

Evaluate whether a geometrically feasible one-block bridge remains executable
in MuJoCo when one physical or execution parameter is randomized at a time.

## Common setup

- Robot: Unitree Go2 with the RobotLab locomotion policy
- Task: climb a movable 9 cm block and continue onto an 18 cm platform
- Block size: `0.8 m x 0.8 m x 0.09 m`
- Nominal block mass: `5 kg`
- Nominal global friction coefficient: `0.8`
- Nominal block-platform gap: `0 cm`
- Trials per condition: `N=30`
- All non-tested parameters were held at their nominal values

Two success rates are reported:

1. **Physical goal success:** the robot remained on the platform for at least
   `0.35 s`, with base height at least `0.40 m`, base edge margin at least
   `0.12 m`, absolute roll and pitch at most `30 deg`, and all four leg bodies
   registering platform contact during the hold window.
2. **Sequence-ready success:** physical success was achieved and the terminal
   state also satisfied final yaw error at most `20 deg`, final edge margin at
   least `0.12 m`, absolute final roll and pitch at most `30 deg`, all four legs
   represented in the platform-contact history, block translation at most
   `5 cm`, and block tilt at most `10 deg`.

The four-leg condition is accumulated over the `0.35 s` hold window; it does
not require all four feet to be simultaneously in contact in one frame. A
transient gap contact is recorded separately and does not automatically make a
trial fail if the robot recovers and satisfies every terminal condition.

Failure modes and gap-contact events were also recorded. These labels describe
how a trial failed; they are not treated as mutually exclusive theoretical
categories.

## Experimental design

| Experiment | Randomized variable | Conditions | Sampling in each condition |
|---|---|---|---|
| Friction | Global sliding friction coefficient | `0.2, 0.4, 0.6, 0.8, 1.0, 1.2` | Uniform `+/-0.05` around each value |
| Block mass | Movable-block mass | `0.5m0, 1.0m0, 1.5m0`, where `m0=5 kg` | Uniform `+/-10%` around each mass |
| XY placement | Block lateral displacement and nonpenetrating gap | `2, 5, 8, 10 cm` amplitudes | `dx ~ U(-A,A)`, gap `~ U(0,A)` |
| Block yaw | Block orientation error | `+/-5, +/-10, +/-15, +/-20 deg` | `yaw ~ U(-A,A)` |
| Approach yaw | Initial robot heading error | `+/-5, +/-10 deg` | 15 matched positive/negative pairs |

The mass experiment uses three randomized mass bands with 30 trials each. The
professor's suggestion of five masses with 20 trials each was an example of the
same repeated-parameter design; the current experiment uses fewer mass levels
and more trials per level.

## Success rates

### Friction

| Friction range | Physical goal | Sequence-ready | Observed failures |
|---|---:|---:|---|
| `0.15-0.25` | 18/30 (60.0%) | 18/30 (60.0%) | 12 robot falls |
| `0.35-0.45` | 30/30 (100%) | 30/30 (100%) | none |
| `0.55-0.65` | 30/30 (100%) | 30/30 (100%) | none |
| `0.75-0.85` | 30/30 (100%) | 30/30 (100%) | none |
| `0.95-1.05` | 30/30 (100%) | 30/30 (100%) | none |
| `1.15-1.25` | 30/30 (100%) | 30/30 (100%) | none |

### Block mass

| Mass condition | Sampled mass range | Physical goal | Sequence-ready |
|---|---:|---:|---:|
| `0.5m0` | `2.25-2.75 kg` | 30/30 (100%) | 30/30 (100%) |
| `1.0m0` | `4.5-5.5 kg` | 30/30 (100%) | 30/30 (100%) |
| `1.5m0` | `6.75-8.25 kg` | 30/30 (100%) | 30/30 (100%) |

### XY placement noise

| Noise amplitude | Physical goal | Sequence-ready | Gap-contact events |
|---|---:|---:|---:|
| `2 cm` | 30/30 (100%) | 30/30 (100%) | 0/30 |
| `5 cm` | 30/30 (100%) | 30/30 (100%) | 0/30 |
| `8 cm` | 30/30 (100%) | 30/30 (100%) | 0/30 |
| `10 cm` | 30/30 (100%) | 29/30 (96.7%) | 3/30 |

At 10 cm, one trial reached the platform but ended with excessive yaw error.
Three trials contacted the gap; two recovered and remained sequence-ready.

### Block-yaw noise

| Block-yaw range | Physical goal | Sequence-ready |
|---|---:|---:|
| `+/-5 deg` | 30/30 (100%) | 30/30 (100%) |
| `+/-10 deg` | 30/30 (100%) | 30/30 (100%) |
| `+/-15 deg` | 30/30 (100%) | 30/30 (100%) |
| `+/-20 deg` | 30/30 (100%) | 30/30 (100%) |

### Robot approach-yaw noise

| Approach-yaw range | Physical goal | Sequence-ready | Observed failures |
|---|---:|---:|---|
| paired `+/-5 deg` | 30/30 (100%) | 30/30 (100%) | none |
| paired `+/-10 deg` | 30/30 (100%) | 23/30 (76.7%) | 7 excessive final-yaw errors |

For the paired `+/-10 deg` condition, all 15 positive perturbations were
sequence-ready, while 8 of 15 negative perturbations were sequence-ready. All
30 trials physically reached the platform.

## Failure reasons

Across the 570 retained H=1 trials, 20 trials were not considered sequence-ready. This
aggregate count is descriptive across all tested conditions; it should not be
interpreted as a single success rate for one parameter distribution.

| Primary failure reason | Experiment | Count | Share of the 20 failures | What happened |
|---|---|---:|---:|---|
| Robot fell | Friction `0.15-0.25` | 12 | 60% | Low traction prevented a stable climb/transition; the robot fell before satisfying the platform goal. |
| Bad final yaw | Approach yaw `+/-10 deg` | 7 | 35% | The robot reached the platform, but final yaw error exceeded the `20 deg` continuation limit. All seven cases used negative initial-yaw perturbations. |
| Bad final yaw | XY placement `10 cm` | 1 | 5% | The robot reached the platform after a large gap placement, but final yaw error was `-21.91 deg`. |

Under the immediate physical-goal metric, there were 12 failures and all 12
were robot falls. The eight bad-yaw cases were physical successes but were not
sequence-ready.

### Failure interpretation

- **Low-friction robot falls:** the failed low-friction trials had mean sampled
  friction `0.176`, compared with `0.223` for successful trials in the same
  band. The movable block remained within the block-stability thresholds; the
  observed failure was loss of robot traction/stability rather than block
  sliding or toppling.
- **Approach-yaw failures:** all 30 robots climbed successfully, but negative
  approach errors of approximately `-7.29 deg` or larger in magnitude produced
  final yaw errors of about `-24.8` to `-32.4 deg`. These terminal states were
  unsuitable for the next action.
- **10 cm placement failure:** the failed trial had a sampled gap of `9.26 cm`.
  The right-front leg entered the gap and the robot recovered onto the platform,
  but the final yaw remained outside the continuation limit.
- **Recovered gap contacts:** three 10 cm placement trials entered the gap. Two
  recovered and passed all final-state checks, so gap contact is reported as a
  non-exclusive event rather than an automatic failure.
- **Unobserved failure modes:** no retained H=1 trial failed because of block
  sliding, block toppling, unsafe final edge margin, bad final roll/pitch, or
  missing final four-leg support.

## Summary

- Low friction was the only parameter that reduced physical goal success:
  `60%` success and 12 robot falls in the `0.15-0.25` band.
- Initial robot approach yaw affected the quality of the final state. At
  `+/-10 deg`, physical success remained `100%`, but sequence-ready success
  decreased to `76.7%`.
- The tested block-mass ranges and block-yaw ranges produced `100%` success.
- XY placement noise produced no failures through 8 cm. At 10 cm, sequence-ready
  success was `96.7%`.

![H=1 success-rate overview](diagnostics/h1_figures/h1_success_rate_summary.png)
