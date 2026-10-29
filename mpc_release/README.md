# Frozen H=1 and H=5 MPC controller

This release contains the September 2026 MuJoCo execution interfaces used for
H=1 retests and H=5 five-placement trials. H denotes task placements, not the
optimization horizon. The robot is Unitree Go2. Pickup and transport use abstract
object transfers; these are simulation results, not physical grasping or hardware
validation.

## Source and provenance

- `experiments/mpc_h5_sampling/`: frozen complete-route MPC interface.
- `experiments/mpc_h1_retest/`: frozen H=1 adapter and measurement interface.
- `experiments/go2_convex_mpc_upstream/`: vendored runtime source and models from
  [go2-convex-mpc](https://github.com/elijah-waichong-chan/go2-convex-mpc), commit
  `1c63c6a762779887ab0431fd60db681dede6cb32`; upstream MIT license is preserved.
- The project adapts upstream convex MPC with terrain gait, contact handoffs,
  torque constraints, body adjustment, placement physics, and trial recording.
- `source_sha256.json` verifies every copied runtime/model file byte-for-byte.
  `h1_experiment_dependencies.json` and `h5_experiment_dependencies.json` retain
  the matching subset of original experiment dependency hashes. Full local
  manifests were checked before packaging (123 H1 and 92 H5 dependencies).

The original controller files are unchanged. `run.py` is a publication wrapper.
Batch campaign utilities are preserved for provenance; their full historical
input ledgers and trajectory archives are not included in this controller release.
Use the single-case wrapper below for the included examples.

## Environment

Use Python 3.10 with MuJoCo, NumPy, SciPy, CasADi and Pinocchio. The robotics
Pinocchio pip distribution is named `pin`. Video output additionally uses ImageIO
and imageio-ffmpeg. `validated_versions.json` records the installed versions
observed during this publication check; it is not an archived experiment
package lock. The vendored upstream environment.yml is upstream guidance and
predates the local experiment environment.

One environment setup matching the observed Python packages is:

```bash
python -m pip install numpy==2.2.6 scipy==1.15.2 mujoco==3.12.0 casadi==3.7.2 pin==4.1.0 imageio==2.37.0 imageio-ffmpeg==0.6.0
```

The existing Windows environment was used for validation; the installation
command has not been verified in a newly created environment. For a conda-style
Windows environment, its `Library/bin` directory must be on PATH before Python
starts. Child processes inherit the environment directly.

## Run

From the repository root, with that Python environment active:

```bash
python mpc_release/verify.py
python mpc_release/run.py --mode h1 --output mpc_runs/h1_example
python mpc_release/run.py --mode h5 --output mpc_runs/h5_example
```

Append `--viewer` for an interactive viewer. Output directories must be new.
Use `--case path/to/case.json` for another predeclared case in the same schema.
The H1 example is the existing first 50 g panel case, with its original sampled
parameters. The H5 example is the first existing formal perturbation case.
Neither example is selected as a successful demonstration. Execution writes
trajectory, configuration, physical parameters and outcome files. For a short
engineering initialization check, append `--duration 1`; that is not a trial
success measurement. H1 has separate physical, continuation and usable outcomes;
completion alone does not establish block stability.

The frozen H5 nominal configuration is retained at
`diagnostics/mpc_h5_light_2026-09-11/candidate_release/nominal_settings.json`.
No new controller tuning or scientific trial campaign is part of publication.
