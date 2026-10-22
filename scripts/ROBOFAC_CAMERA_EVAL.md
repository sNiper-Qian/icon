# Source-verified RoboFAC camera-matched evaluation

This evaluation does not use the legacy numbered RoboFAC videos. The source
rebuild must finish and publish a complete `verified_pairing_manifest.json`.

`prepare_robofac_camera_eval.py` can cache camera evidence while that rebuild
runs. It pins a distinct successful context with the same task and simulation
environment for each eligible query. Environment is only a candidate filter:
acceptance additionally needs checksum-bound manual camera review or a direct
stationary-background feature comparison. Matches are never propagated
transitively. Uncertain views and queries without a suitable context are
excluded and enumerated in `pairs.json`.

Automatic checks use five frames, stationary SIFT features outside the central
object region, mutual descriptor matching, near-identity pixel coordinates,
and spatial coverage thresholds. This is conservative visual evidence, **not
calibrated camera extrinsics or a guarantee against every false match**. The
regression tests include the reviewed cross-view red-bowl, red-cube, and
microwave examples. Low-texture scenes can be excluded even when their cameras
actually agree. Reviewed pairs can still be retained in those cases.

`eval_robofac_camera_manifest.py` validates source/video checksums and evaluates
the frozen pairs without changing checkpoint conditioning. Each whole query is
evenly subsampled to eight frames; context uses eight evenly spaced frames with
both endpoints. Short query prefixes are padded by the existing sampler.

- Policy ranking: all eligible qualities, one whole-trajectory input per query;
  final-frame reward for `kendall_last` and success/failure differences.
- Reward alignment: successful queries only, every prefix of the rebuilt
  32-frame video; compare prefix-final predictions with temporal progress.
- Labels are ordinary temporal labels for evaluation, not DTW-cache labels.
- Language and context models use identical queries. The language model's
  checkpoint collator ignores the attached context. Context-only conditioning
  and progress tokens are retained for the context model.
- Predictions are journaled for restart; a different pair-manifest hash or
  checkpoint cannot reuse the same output directory.

The full run uses `run_robofac_full_camera_eval.py`, which waits for the audit
manifest, starts context step 5250 and language step 4750, and writes
`comparison.json` / `comparison.md` only after both evaluations succeed.
`--allow-subset --pilot-one-task` is solely for a separately labelled smoke
test, not the full run. Existing training jobs are not stopped or reconfigured.
