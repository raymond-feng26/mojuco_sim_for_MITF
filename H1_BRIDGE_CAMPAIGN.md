# H=1-v2 Three-Height Bridge Campaign

## Purpose

This campaign follows the direct-platform height calibration.  It tests whether
a movable block makes a higher platform physically and operationally reachable
when direct climbing is unreliable, and maps failures caused by contact,
placement, orientation, mass, and footprint changes.

The retained 12--30cm direct-platform CSV is a control dataset and is not
modified by this campaign.

## Height cases

| Case ID | Movable block height | Fixed platform top | Direct-platform control result |
|---|---:|---:|---|
| `u13p5_p27` | 13.5cm | 27cm | 19/30 physical, 13/30 continuation-ready |
| `u14p5_p29` | 14.5cm | 29cm | 11/30 physical, 9/30 continuation-ready |
| `u15_p30` | 15.0cm | 30cm | 4/30 physical, 3/30 continuation-ready |

The block is square, initially flush to the platform edge, and has a top height
equal to half the platform height in every case.

## Common nuisance noise

All conditions retain the following random variables unless the condition is
explicitly sweeping that variable:

| Variable | Background distribution |
|---|---|
| Sliding friction | `U(0.75, 0.85)` |
| Block mass | `U(4.5, 5.5)` kg |
| Constrained placement | lateral `dx ~ U(-2cm, 2cm)`, gap `g ~ U(0, 2cm)` |
| Block yaw | `U(-5 deg, 5 deg)` |
| Approach yaw | `U(-3 deg, 3 deg)` |

This deliberately prevents optimistic one-factor-at-a-time rates.  For example,
the mass sweep still includes small placement, orientation, friction, and
approach errors.

## Conditions per height

Each condition has 30 trials and writes its own CSV.  The full campaign has 28
conditions per height, 84 CSV files, and 2520 trials total.

| Family | Conditions |
|---|---|
| Mild joint baseline | all background noise active |
| Friction | centers `0.2, 0.4, 0.6, 0.8, 1.0, 1.2`, each with a +/-0.05 uniform band |
| Mass | centers `0.5, 1.0, 2.5, 5.0, 7.5kg`, each with +/-10% variation |
| Block side | `0.8, 0.6, 0.4m` |
| Constrained XY placement | amplitudes `2, 5, 8, 10cm` |
| Block yaw | amplitudes `5, 10, 15, 20 deg` |
| Approach yaw | paired, sign-balanced amplitudes `5, 10 deg` |
| Small/light interaction | `0.8, 0.6, 0.4m` sides, each at `0.5kg` with +/-10% variation |

## Success and failure bookkeeping

Platform physical success and continuation-ready success remain separate.
Bridge runs additionally require that at least two different leg bodies contact
the movable block before reaching the platform.  This prevents a rare direct
climb from being counted as a bridge success.

Each CSV records the actual sampled geometry, mass, density, friction,
placement, yaw, approach yaw, bridge-use result, block displacement, block
tilt, final support, and failure mode. Partial writes use a `.partial` suffix
and are never promoted to a final condition CSV. The campaign also records
per-trial wall time and, by default, turns a trial exceeding 60 seconds into a
`wall_time_timeout` failure rather than stopping the remaining sweep.

## Commands

Run the commands from the Python/MuJoCo environment that was used for the
previous H=1 simulations.

Smoke test (two trials, first height, background-noise baseline only):

```powershell
python h1_bridge_campaign.py --suite baseline --height-case u13p5_p27 --num-trials 2 --output-dir diagnostics/h1_v2/bridge_campaign_smoke
```

Full three-height campaign:

```powershell
python h1_bridge_campaign.py --suite all --num-trials 30 --output-dir diagnostics/h1_v2/bridge_campaign_2026-08-04
```

If an interruption happens after complete condition CSVs have been written,
resume without rerunning those conditions:

```powershell
python h1_bridge_campaign.py --suite all --num-trials 30 --output-dir diagnostics/h1_v2/bridge_campaign_2026-08-04 --resume
```

If the campaign stops while a `.partial` file exists, `--resume` validates it,
renames it to a timestamped `.partial.interrupted_*` archive, and reruns that
one condition from its original seeds. Completed final `.csv` files remain
untouched. The console prints `TRIAL <condition> i/30 seed=<n>` before each
trial, so a slow trial can be identified immediately. Use
`--max-trial-wall-time-s 120` if the normal 60-second watchdog is too short on
your machine.