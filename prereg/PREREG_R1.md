# PREREG_R1 (DRAFT 2, NOT LOCKED): component-filtered pseudo-labels for retinal lesion transfer, DDR to IDRiD

Status: draft 2026-11-14. Supersedes `PREREG/PREREG_R1_DRAFT.md` (kept unchanged). Nothing in R1 has been trained or
run. Binding only when copied to `PREREG/PREREG_R1.md` with its sha256 in `PREREG/PREREG_R1.md.sha256`.

Change from draft 1, decided by the user on 2026-11-14 before any model existed: the confirmatory question is now
whether filtering pseudo-labels by component improves the adapted model (pixel AUPR on IDRiD), not whether it cleans
one mask. Mask-level lesion F1 becomes secondary. A go/no-go check on DDR valid is added.

## 1. Why this benchmark (the thesis argument, fixed before any result)
- Part 1 found that component selection could not help on ISIC, BUSI and M&Ms because those images mostly hold one
  object, so keep-largest is already near the oracle (D-10). This predicts that selection matters where images hold
  many objects.
- R0 (ground truth only, `RESULTS/r0/`) confirms that regime for retinal lesions: keep-largest on a perfect
  prediction keeps 2.2 % of IDRiD hard-exudate lesions and 10.7 % of haemorrhages; median lesions per image are 83
  and 18. DDR: 11.5 % and 22.9 %, medians 22 and 9.
- The hypotheses below were formed after reading R0. R0 contains no model output.

## 2. Fixed from R0
- Confirmatory lesion types: EX and HE. MA descriptive only (70 % of DDR MA components are 4 px or smaller at 512 px,
  23 % at 1024 px). SE excluded (IDRiD: 40 images, 150 lesions).
- Input: crop to the fundus bounding box (max RGB > 10 after a 5 × 5 median filter), resize to 1024 × 1024, bilinear
  for images, nearest for masks. All scoring at 1024 × 1024. 4-connectivity everywhere.

## 3. Data roles (IDRiD labels are never used for training, fitting or selection)
| set | images | role |
|---|---|---|
| DDR train | 383 | supervised training of teacher and student |
| DDR valid | 149 | checkpoint selection, operator fitting, go/no-go, abort rule |
| DDR test | 225 | in-domain report only |
| IDRiD train (official) | 54 | unlabelled pool for pseudo-labels |
| IDRiD test (official) | 27 | confirmatory test |
The IDRiD train labels are read once, after the run, only for the oracle arm and the pseudo-label quality table
(descriptive, section 7).

## 4. Pipeline (all hyperparameters fixed in the R1 package README and sha-pinned before the run)
1. Teacher: one 2D U-Net (architecture and code pinned by sha256 in the package), 4 sigmoid outputs (MA, HE, EX, SE),
   BCE + soft Dice per channel, DDR train only. Seeds 0, 1, 2. Checkpoint: best mean AUPR over EX and HE on DDR valid.
2. Abort rule A1 (DDR valid, seed mean): AUPR below 0.35 for EX or below 0.20 for HE stops the run. Nothing else is
   read. Retraining needs an amendment.
3. Operator fitting on DDR valid, per lesion type, seeds pooled, threshold 0.5 on the teacher's probability:
   - size: minimum area A from {4, 8, 16, 32, 64, 128} px maximising mean per-image lesion F1.
   - sel: the P1 reduced selector (L2 logistic regression by Newton's method, λ as in P1). Features own_mean_prob,
     own_max_prob, log area, size_rel_largest, dist_to_largest, n_components. Label: overlaps the ground truth by at
     least 1 px. Keep threshold from 0.05 to 0.95 in steps of 0.05, maximising mean per-image lesion F1.
   - A2: fewer than 50 false components on DDR valid for a lesion type means sel is not fitted for it and its
     hypotheses are reported as not testable.
4. Go/no-go G (DDR valid only, before any IDRiD prediction is made): headroom = lesion F1 of oracle filtering (keep
   components that overlap the ground truth) minus lesion F1 of none, per image, seed mean. If headroom is below 0.05
   for both EX and HE, stop after step 4 and report. Otherwise continue with every lesion type.
5. Pseudo-labels: each teacher seed predicts IDRiD train. Per channel, threshold 0.5, then the operator. Components the
   operator removes are set to ignore (no loss), so a wrongly removed true lesion is not taught as background. Pixels
   below 0.5 are background.
6. Students, initialised from the same-seed teacher, fine-tuned for a fixed number of iterations on DDR train (true
   labels) plus IDRiD train (pseudo-labels), equal sampling of the two sources. Arms:
   - st-none, st-size, st-sel: pseudo-labels filtered by that operator;
   - ft-src: same fine-tuning schedule on DDR train only (controls for extra training);
   - st-oracle: pseudo-labels filtered with IDRiD train labels (upper bound, descriptive only);
   - teacher: no adaptation.
7. Every arm is scored on IDRiD test (27 images) and DDR test.

## 5. Endpoints
- Primary: per-image pixel AUPR on IDRiD test (average precision over the image's pixels inside the fundus crop),
  seed-averaged per image, computed on images that hold the lesion.
- Secondary: dataset-level pooled AUPR (the IDRiD challenge metric) with case-bootstrap CI; pixel Dice at 0.5;
  per-image lesion F1 (definition in draft 1 §5) and the granularity-controlled F1 (ground-truth lesions closer than
  3 px merged); the same for DDR test; MA; and mask-level filtering of the teacher (none, lcc, size, sel) on IDRiD test.

## 6. Confirmatory hypotheses (one-sided, EX and HE, Holm over the 4 tests)
- H-R1: st-sel beats st-none on the primary endpoint.
- H-R2: st-sel beats st-size on the primary endpoint.
- Supported when the Holm-adjusted one-sided Wilcoxon signed-rank p (zero differences dropped) is below 0.05 AND the
  case-bootstrap 95 % CI of the mean paired difference (2000 resamples, seed 12345) lies above 0. P1's "median > 0"
  condition is not used here; this is stated before any R1 output exists.
- Positive control C-R (not counted in Holm): st-none beats teacher, or ft-src beats teacher. If both fail, adaptation
  did nothing, and H-R1 and H-R2 are reported but not interpreted as evidence about filtering.
- Power note: 27 test images per lesion type. A small true gain may not reach significance. The pooled AUPR and
  DDR-test results are reported either way.

## 7. Descriptive, after the run
- Pseudo-label quality on IDRiD train (labels read here only): lesion precision and recall, and pixel precision, per
  operator.
- Gap closed: (st-sel − st-none) / (st-oracle − st-none), with bootstrap CI.

## 8. Integrity (as in P1)
MANIFEST check; checkpoint sha256 per seed and arm; every probability in [0, 1]; the shipped selector refit locally
within 1e-6; fitted A and thresholds reproduced locally from the DDR valid dumps.

## 9. Compute and floor
18 training runs: 3 teachers plus 3 seeds × 5 trained student arms (teacher is not retrained). If the server falls behind, the floor is seeds 0 and 1 with the
same tests, decided before any IDRiD test output is read and recorded in an amendment.

## 10. Changes
The locked file is never edited. Corrections go in amendments.
