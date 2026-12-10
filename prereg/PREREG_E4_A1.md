# PREREG_E4 amendment A1 (2026-11-28, before any E4 file was built or run)

Governs together with `PREREG/PREREG_E4.md` (sha256 c26d3587..., commit e2c4100). Later text governs where they differ.

## A1.1 Use of the target-test labels (correction of section 3, last bullet)
The locked text says target-test labels are read only by the scoring step. That is inaccurate: the pinned trainer's
inference step, run with `--labelled` on target test, also reads them to write its per-image metrics (as in Chapter 5
R5). Corrected text:

- The pool's labels are read only after its pseudo-labels are written, for measurement. Target-test labels are read
  only by the inference step (for its per-image metrics) and by the scoring step. No training, no checkpoint choice and
  no other E4 choice uses target test.

No hypothesis, endpoint, rule, arm, count or threshold changes.
