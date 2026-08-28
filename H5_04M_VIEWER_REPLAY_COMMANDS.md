# H=5 0.4 m viewer replay commands

Run these commands from `C:\Washu25-26\summer_mujoco_sim` in PowerShell.
The launcher uses the working Python 3.13 installation directly, so do not run
the replay script through the repository `.venv`.

Each replay reads the formal 2026-08-24 manifest and CSV files, verifies the
frozen file hashes and reconstructed placement pose, and leaves the viewer open
with physics paused at the final success or failure state. Close the viewer to
return to PowerShell. No replay writes to the formal result directory.

## Recommended meeting sequence

### 1. Exact nominal success

```powershell
.\run_h5_replay_04m.ps1 --condition-id nominal --trial-index 0
```

Expected: all five placements and the complete sequence pass.

### 2. P4 yaw error that still completes the full sequence

```powershell
.\run_h5_replay_04m.ps1 --condition-id p4_yaw_05deg --trial-index 0
```

Expected: P4 has -4.5903 degrees of yaw error; the sequence still passes 5/5.

### 3. P1 local bridge success followed by a much later failure

```powershell
.\run_h5_replay_04m.ps1 --condition-id p1_lateral_02cm --trial-index 5
```

Expected: P1 has +1.2200 cm lateral error. The robot crosses P1, P2, and P3,
then fails much later while climbing onto plane3 in Phase 19. This is the best
example of local bridge success not implying full-sequence success.

### 4. P3 gap local failure

```powershell
.\run_h5_replay_04m.ps1 --condition-id p3_gap_02cm --trial-index 4 --show-contacts
```

Expected: P3 has a 1.0227 cm gap. The robot remains upright but cannot cross to
plane5 and times out in Phase 9.

## Additional useful examples

### P5 lateral error that still succeeds

```powershell
.\run_h5_replay_04m.ps1 --condition-id p5_lateral_02cm --trial-index 9
```

Expected: the final placement has +1.4800 cm lateral error and the complete
sequence passes.

### Capsize-associated MuJoCo warning

```powershell
.\run_h5_replay_04m.ps1 --condition-id p2_gap_02cm --trial-index 9 --show-contacts
```

Expected: P2 has a 0.5736 cm gap. The robot capsizes before the large-control
warning; the warning is a consequence of the failed pose, not the original
cause of failure.

### Downstream safety refusal after an earlier error

```powershell
.\run_h5_replay_04m.ps1 --condition-id p2_gap_02cm --trial-index 5
```

Expected: the noisy P2 placement is executed and crossed, but the changed
arrival pose puts the robot too close to the later nominal P3 target. The P3
appearance is refused by the safety check in Phase 8B.

## More local-success, later-failure examples

These trials all cross the bridge containing the tested placement before they
fail later in the sequence. Their logs contain no actuator warning, safety
refusal, unexpected exception, or invalid initial penetration.

### P1 gap passes locally, then P3 fails

```powershell
.\run_h5_replay_04m.ps1 --condition-id p1_gap_02cm --trial-index 13
```

Expected: P1 has a 1.711 cm gap. The robot reaches plane1 after P1, continues
through P2, and later fails while crossing P3 in Phase 9.

### P2 lateral error passes locally, then the late plane1 lane fails

```powershell
.\run_h5_replay_04m.ps1 --condition-id p2_lateral_02cm --trial-index 21
```

Expected: P2 has +1.124 cm lateral error. The robot crosses P2 and P3, then
fails much later while moving toward the plane3 lane in Phase 18.

### P2 yaw error propagates to the final bridge

```powershell
.\run_h5_replay_04m.ps1 --condition-id p2_yaw_05deg --trial-index 14
```

Expected: P2 has +2.027 degrees of yaw error. The robot crosses P2, P3, and P4,
completes placement 5/5, and finally times out while climbing onto plane4 in
Phase 21.

### P3 lateral error passes locally, then the final bridge fails

```powershell
.\run_h5_replay_04m.ps1 --condition-id p3_lateral_02cm --trial-index 4
```

Expected: P3 has +1.772 cm lateral error. The robot reaches plane5 after P3,
later crosses P4, and finally fails while climbing onto plane4 in Phase 21.

### P4 near-maximum gap passes locally, then the final bridge fails

```powershell
.\run_h5_replay_04m.ps1 --condition-id p4_gap_02cm --trial-index 1
```

Expected: P4 has a 1.901 cm gap. The robot crosses P4, reaches plane3, and then
fails while climbing the final P5 bridge in Phase 21.

### P4 large yaw error passes locally, then the final bridge fails

```powershell
.\run_h5_replay_04m.ps1 --condition-id p4_yaw_05deg --trial-index 16
```

Expected: P4 has -4.059 degrees of yaw error. The robot crosses P4, reaches
plane3, and later fails while climbing the final P5 bridge in Phase 21.

## Options

Use a wider camera view:

```powershell
.\run_h5_replay_04m.ps1 --condition-id p3_gap_02cm --trial-index 4 --camera-distance 6.5
```

Show contact points and forces by adding:

```text
--show-contacts
```

Run the same exact replay without a viewer:

```text
--no-viewer
```

Do not add `--skip-hash-check` for a paper meeting. A hash mismatch means the
current code, arena, policy, or experiment runner no longer matches the formal
campaign.
