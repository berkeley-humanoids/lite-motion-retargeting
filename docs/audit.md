# Motion conversion audit

The baseline is `1c3f4ed` on the MMD branch, including the local music timing change. The audit covers the LMR
checkout and its reachable history. Separate worktrees, the deployed datasets and the pinned solver are unchanged.

## Performance

Measured wall time includes process startup, reading the source, writing all five layers, solving, QA, span tables
and the blueprint. Both builds used fresh output directories on the same 24-core Core Ultra 9 285K. There were no
failed jobs. These are small local workloads, not estimates for every dataset.

| Input | Original | Updated | Speedup |
| --- | ---: | ---: | ---: |
| Three LAFAN1 takes, three workers | 163.807 s | 88.313 s | 1.85× |
| One synthetic 1,801-frame VMD, one worker | 12.257 s | 7.509 s | 1.63× |

The LAFAN1 run used `fallAndGetUp1_subject1`, `obstacles1_subject1` and `walk1_subject1`. A second parallel run
took 88.425 s. The old default was one solver thread per worker. The new default gave eight threads to each of three
workers and 16 to the single worker. LAFAN1 user CPU time rose from 371 to 605 seconds. The wall-time gain costs CPU.
At the old thread budget these speedups do not apply. Setting OPENBLAS_NUM_THREADS to 1 and GOMP_SPINCOUNT to 0
gave 87.164 s, too small a difference to justify overriding those settings.

The 2× target would require 81.904 s. The slowest take spent 76.73 s inside the pinned solver and 84.205 s in
the complete solve step including setup and QA. No iteration limits, tolerances, frame rates or eligibility filters
were relaxed. The main remaining costs are in the external solver and its input and QA routines.

For each take the recorded joint and root arrays, step indices, QA dictionaries and human and robot span tables
matched exactly after excluding the measured solve time. The LAFAN1 comparison covered 27,232 robot frames.
An experimental Bézier shortcut changed a VMD robot coordinate by 2.98e-8 and was removed. The VMD used the
test VRM and every named bone keyed every six frames with zero translation and an X rotation of
`10 * sin(frame / 50)` degrees. The five private dances were unavailable locally.

To repeat the LAFAN1 comparison, use both revisions with the same rig and input folder. Run from each checkout
with a new output directory and no other solves running.

```bash
uv sync --frozen
time uv run --no-sync build --dataset lafan1 --root "$INPUT" --out "$OUTPUT" --workers 3 \
  --segments fallAndGetUp1_subject1 obstacles1_subject1 walk1_subject1
```

Compare `read_robot(read_recording(path))` for each Lite Pro recording, including `Solution.steps()`,
`Solution.qpos` and `Solution.info["qa"]`. Check both tables through `read_spans`. Byte comparisons of RRD
files include recording metadata and timing.

## Findings and evidence

| Contract | Counterexample or check | Change |
| --- | --- | --- |
| One value per bone and frame | Duplicate final key makes the interpolation denominator zero | Stable last-key selection |
| IK switches are chronological | An off key at frame 8 followed by an on key at frame 2 breaks binary search | Stable sort before sampling |
| A half turn maps a vector to its negative | Opposite vectors have a zero cross product and previously produced identity | Pick a perpendicular axis |
| A motion has a valid clock | Zero, negative and nonfinite rates entered the pipeline | Reject them at the reader |
| Trial and reset labels cover the take | At 100 Hz, 0.29 times 100 rounds below 29. Truncating the end lost frame 29 | Use the same half-open slice for trial and reset |
| A known pose can fill both ends | Slerp requires two keys even if all gaps should hold one pose | Broadcast one known pose and reject no known poses |
| Missing capture frames stay missing | NaN passes NumPy's truth test for a nonzero row | Require finite channels and trim only exterior stray runs |
| Failed rebuilds preserve previous spans | Replacing all requested IDs deleted rows for failed jobs. An empty table lacked time columns | Merge successful IDs only and skip empty updates |
| A wheel can load its robot | The source layout assumed assets above the installed package | Package the robot and keep the private rig external |

The six skeleton maps were transposed into one 19-row table. All 114 values and key order were compared with
the baseline. Python under `src/` went from 4,073 to 4,020 lines. Tests, proof checks and documentation grew.
A 50% reduction has not been established as compatible with six readers, five layers, the viewer and public CLIs.

## What is proved

Run `uv run tools/prove_invariants.py`. Z3 checks that the negation of each claim is unsatisfiable under its
assumptions. It models exact real and integer arithmetic. Python rounding, native libraries and file I/O remain
outside the proof.

- Integer steps between the rounded endpoints equal the steps in the inclusive interval with 1e-9 step slack.
- For ordered insertion points inside a take, a frame is in exactly one of the trial slice and its complement.
  Overlapping trials may legitimately have more than one label.
- Given a target below a hip and within horizontal reach, the vertical correction lands on the outer reach sphere.
  No smaller nonnegative correction suffices for that leg. A target farther sideways than the entire leg length
  is a counterexample to unconditional reachability. Simultaneous two-leg feasibility is unproved.
- The scalar part of a quaternion times the conjugate of another equals their dot product. Its square is invariant
  under a sign flip. Interpreting it as an angle assumes unit inputs.

## Regression coverage and remaining limits

Run `uv run pytest`. Hypothesis exercises the MMD root, clock, rate, straight-leg and IK cases, HiPHI short spines,
BVH gap filling and floor placement, RoboMoCap warm-up, swapped markers, carry reconstruction, missing viewer
objects, span object names, hand geometry, sole heights, request lengths and partial rebuilds. The existing live
server test opens segments and checks registration. The SEED bridge test requires the private SEED input.

The history includes squashed fixes and retired implementations. G1 joint locking and waist pitch, the original
pelvis shift, ReActor capacity and UMR direction selection have no corresponding execution paths after the rewrite
in `0f69aae`. The mesh sole test covers the current geometry, not the historical capsule implementation.
Full-catalog registration at SEED scale, the solver's physical contact accuracy on real held objects, actual
private MMD captures and every historical branch have not been verified. Recording replacement is atomic per file.
A crash between layer writes can still leave mixed versions. Rebuilding a take with no eligible span can also leave
old downstream recordings on disk. Use a fresh output directory for a complete dataset replacement.
