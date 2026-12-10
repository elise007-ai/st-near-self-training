# PREREG_R2S0: stage 0 of plan R2 — do missed lesions taught as background cause the self-training harm?

Date: 2026-11-15. Approved by the user's go-ahead "add m&ms as stage 3 and build stage 0" on 2026-11-15, given in
reply to the proposal to lock a stage 0 pre-registration and build its package. Plan: `PREREG/PLAN_R2_STAGES.md`.
Binding once its sha256 is in `PREREG/PREREG_R2S0.md.sha256`. No stage 0 model or output exists at lock time.

## 1. Facts known before this file (R1, D-17)
- Every R1 student trained on IDRiD pseudo-labels scored below its teacher on IDRiD test (EX per-image AP: teacher
  0.6875, st-none 0.6727, st-oracle 0.6704). The oracle component filter did not help.
- R1 'none' pseudo-labels on the IDRiD pool have lesion precision / recall: EX 0.90 / 0.45, HE 0.59 / 0.59,
  MA 0.71 / 0.39. Every pixel below p = 0.5 was a background target.
- The hypothesis below was formed after reading the IDRiD test results. Stage 0 is therefore a mechanism test on the
  test set already seen. It makes no claim about a method, and confirmation is left to stage 2 (a new domain).

## 2. Inputs, reused read-only from the R1 server output (`r1_out`)
- Teachers seed 0, 1, 2, checkpoint sha256:
  - seed 0: d6d01359ca713ece7d50e35ff39ef0da26c8fa76bc4c505eee7cebbdee7e87e3
  - seed 1: 66c7e8063f7b0658036685d869a83757f2d7fb5f7eb2349fcb182707ded6fc72
  - seed 2: 917ec3cc24a7228f7e181dcbca4a960b503779423be74f45fe8cdad0044d8616
  A mismatch stops the run.
- R1 code, unchanged and pinned: `r1_core.py` e556dd15...b351, `r1_torch.py` 4c90f652...745f, `r1_config.json`
  3a1a5940...9b36. The preprocessed images, the teachers' IDRiD-pool probability dumps and R1's 'none' and
  'oracle' pseudo-labels are taken from `r1_out`.
- Gate G0: R1's stored 'none' and 'oracle' pseudo-labels for each seed are recomputed from the teacher dumps (and,
  for 'oracle', the pool labels). Any mismatch stops the run.
- Comparators taken from the adjudicated R1 return (no retraining): the teacher and st-none metrics on IDRiD test and
  DDR test. Their files must match the R1 return MANIFEST.

## 3. Arms (students; everything as R1's students: R1 config, 6 000 iterations, init from the same-seed teacher,
torch seed = seed + 100, half of each batch from the IDRiD pool)
- **st-recall_oracle (the test):** R1 'none' pseudo-labels, except that every true lesion pixel of the pool that
  'none' marks as background becomes ignore. Labels and the remaining background are unchanged.
- **st-both_oracle (descriptive):** R1 'oracle' pseudo-labels (false components ignored), plus the same recall-side
  ignore.
- **st-truelabel (descriptive ceiling):** the pool's true labels, no ignore.
- **st-none-rerun, seed 0 only (descriptive noise check):** R1's st-none seed 0, rerun with identical inputs. The
  difference from R1's st-none seed 0 measures run-to-run variation.
Every arm is inferred on IDRiD test (27) and DDR test (225).

## 4. Hypotheses (IDRiD test, EX and HE, one-sided, Holm over 4)
Primary endpoint: per-image pixel AP over the images that hold the lesion, seed mean per image (as R1 §5).
- **H-S0a (mechanism):** st-recall_oracle beats R1's st-none.
- **H-S0b:** st-recall_oracle beats the teacher.
- Supported when the Holm-adjusted one-sided Wilcoxon signed-rank p (zero differences dropped) is below 0.05 AND the
  case-bootstrap 95 % CI of the mean paired difference (2000 resamples, seed 12345) lies above 0.

## 5. Gate to stage 1 (fixed now)
- Stage 1 is built only if H-S0a is supported for EX or HE.
- If H-S0a fails for both: missed lesions taught as background are not shown to cause the harm. Plan R2 stops, and
  the chapter reports it.
- H-S0b decides how stage 1 is read. If recall_oracle cannot beat the teacher, even a perfect recall-side method
  would not improve on the starting model on IDRiD. In that case stage 1 is reported as such, whatever it finds.

## 6. Descriptive
- st-truelabel and st-both_oracle against the teacher and st-none; MA; DDR test; pooled AP with case bootstrap.
- Noise: mean |per-image AP difference| between st-none-rerun seed 0 and R1's st-none seed 0, per lesion. An H-S0a
  mean effect smaller than this is reported as within run-to-run variation, even if the test is supported.
- Pseudo-label quality on the pool per arm: true lesion pixels as label, ignore and background; false pixels as
  label and ignore.

## 7. Integrity
Return MANIFEST; package MANIFEST equals the shipped one; R1 inputs pinned as in §2; G0; every student initialised
from its own-seed R1 teacher; each inference on its run's checkpoint; probabilities in [0, 1]; no `--limit` in the
real runs; image counts 27 and 225.

## 8. Compute
10 student runs of about 25 min (R1 measured 1 400 to 1 800 s) plus inference: about 5 GPU hours. This replaces
the earlier estimate of 1.5 hours, which counted the test arm alone.

## 9. Changes
This file is never edited. Corrections go in amendments.
