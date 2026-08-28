# H=1 Contact Audit and Mass-Boundary Plan

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: plan
- Origin Date: 2026-08-07
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1

## Objective

Separate genuine policy/geometry failures from MuJoCo contact artefacts, then
locate the transition between the unstable 0.5 kg block and the stable 1.0 kg
block without changing the H=1 task.

## Phase A: contact-validity audit

Replay seven diagnostic source trials under three variants (21 runs total):

1. Exact baseline: original seed, nuisance sample, timestep, and solver.
2. `yaw0`: preserve the seed and every other sample but force the block yaw to
   zero, removing the yaw-created wedge at the block/platform seam.
3. `dt1ms`: preserve the exact geometry but halve the model timestep from 2 ms
   to 1 ms. Controller decimation changes from 10 to 20 so the policy remains
   at 50 Hz instead of accidentally running twice as often.

The seven cases cover a repeated 0.8 m failure, a rear-leg seam failure, a true
light-block topple, a successful 0.6 m control, both viewer-confirmed legacy
penetration/drag episodes, and a low-friction explosion.

The runner records calf/block and calf/platform contact count, deepest contact
distance, maximum normal contact force, maximum absolute acceleration,
velocity, and control, plus the yaw-dependent maximum seam opening.

Interpretation:

- Baseline failure fixed by `yaw0`: seam geometry/contact sensitivity.
- Baseline failure fixed only by `dt1ms`: timestep/solver sensitivity.
- Failure stable across all three without extreme diagnostics: policy/task
  failure is the leading explanation.
- Extreme penetration/force/acceleration or explosive block motion: invalid for
  quantitative physical claims, even if MuJoCo deterministically reproduces it.

## Phase B: mass-boundary sweep

At the middle height (14.5 cm block, 29 cm platform), use the 0.6 m block and
the same mild nuisance model as the completed campaign. Run 30 trials each at
nominal masses 0.60, 0.75, and 0.90 kg, with independent seeds 2000-2029 and
the existing +/-10% mass randomization.

Primary metric: final-stable continuation success, defined as continuation
success with final block displacement <= 5 cm and final tilt <= 10 degrees.
Physical reach and continuation success are reported separately. The legacy
`usable_success` field is not the primary metric because it rejects harmless
transient rocking.

## Outputs

- `diagnostics/h1_v2/contact_audit_2026-08-07/contact_audit.csv`
- `diagnostics/h1_v2/mass_boundary_2026-08-07/*.csv`
- Each directory contains a manifest and supports safe resume.

## Execution order

Run Phase A first. Inspect its CSV before treating Phase B as publishable. Phase
B may be launched afterward with a separate command; it never overwrites the
completed 2026-08-04 or 2026-08-05 campaign data.
