# Experiments (plan, from the Chapter 3-4 holding drafts; not final)
- E1 baseline (teacher and student, no compression)
- E2 distillation only
- E3 pruning only
- E4 sequential: distil then prune, and prune then distil (order of compression)
- E5 recovery fine-tuning after pruning (extension, only if justified)
Open design decisions (symmetric vs asymmetric, two pairs vs 2x2, full collection vs candidate pool) are tracked in `docs/decisions.md`.
Run outputs go to `../06_results/`, never into this folder.
