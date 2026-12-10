# PREREG_R2S2 (DRAFT, NOT LOCKED): stage 2 — confirm st-posonly on e-ophtha exudates

Status: draft 2026-11-16. Nothing in stage 2 has been built or run. Binding only when copied to
`PREREG/PREREG_R2S2.md` with its sha256 in `PREREG/PREREG_R2S2.md.sha256`. Plan: `PREREG/PLAN_R2_STAGES.md`.
Two steps, each gated: S2-0 (CPU inventory, no model) and S2-1 (students).

## 1. Why stage 2, and what it may not change
- R4 (D-30): st-posonly (on the target images, every pixel the teacher scores below 0.5 is ignore; positive
  supervision only, background from DDR) beats the R1 teacher on IDRiD-test exudate AP by +0.023 (CI [0.007, 0.043],
  p_Holm 0.026) and beats R1 st-none by +0.038. It was SELECTED on IDRiD, which has now been read four times. It is
  not confirmed.
- Stage 2 confirms it on e-ophtha EX, a dataset no result in this project has touched. The method, the endpoint and
  the hypothesis are fixed BEFORE e-ophtha is seen. The st-posonly rule has no parameter, so nothing is fitted on
  e-ophtha at all.
- Everything carried from R4 is frozen: the three R1 teachers (sha256-pinned), R1's preprocessing (fundus crop,
  1024 px, 4-connectivity), the student schedule (R1 config, 6 000 iterations, init from the same-seed teacher,
  torch seed = seed + 100, half of each batch from the pool), and the primary endpoint (per-image pixel AP over the
  images holding EX, seed mean per image).

## 2. Precondition (before any build), the user acts
- P0: the e-ophtha-EX licence (ADCIS, OPHDIAT) permits use in a thesis and a paper. If it does not, stage 2 does not
  run and the chapter reports R4 as an IDRiD-only result. This is the user's to confirm; the package is not sent
  until then.

## 3. S2-0: e-ophtha-EX inventory (CPU, ground truth only, no model)
Package `server/r2s2_0/` (built now): a layout-aware driver, `eophtha_split.py`, that reuses the pinned R0
`retina_inventory.py` functions (load_mask, resized, stats) for every mask measurement. R0's own file
classification is not used, because its name-token rule would read every image under a folder named `EX` as an
exudate mask. The driver classifies by path: a file under a folder whose name contains "annot" is a mask; any other
image file is an image; a mask pairs with the image of the same stem after a trailing `_EX` is removed. Every file
and its classification is listed. An image without a mask is a healthy image. Per image and size (native, 1024,
512): EX component count, area, n_le4, n_le16, mask size against image size. Outputs `eophtha_files.csv`,
`eophtha_inventory.csv`, `eophtha_split.csv`, `eophtha_split_meta.json`.
- The split is defined here and computed from the inventory, not chosen later. Unit = the image's parent folder if
  that folder holds more than one image (e-ophtha folders are patients), else the image. A unit is an EX unit if any
  of its images holds an EX component. Within each stratum (EX / non-EX units), units are ordered by
  sha256("12345:" + unit) and assigned alternately to pool and test. The assignment is written to
  `eophtha_split.csv` by S2-0 and frozen.
- Abort S2-A0: if the test half holds fewer than 20 images with EX, stage 2 is reported as underpowered and S2-1
  does not run (27 IDRiD test images gave CI half-width about 0.018; fewer than 20 EX images cannot support the
  confirmatory claim).
- The inventory reads only ground truth. It fixes no model behaviour; it fixes the split and checks power.

## 4. S2-1 (GPU, only if P0 holds and S2-A0 passes): about 3 GPU hours
- Preprocess e-ophtha with R1's exact pipeline (fundus crop, 1024 px bilinear image, nearest masks; EX channel from
  the EX ground truth, the other three channels empty since e-ophtha-EX annotates only exudates).
- Each R1 teacher (seeds 0, 1, 2) predicts the e-ophtha pool (unlabelled) and the e-ophtha test set. Integrity: the
  plain teacher's e-ophtha prediction uses the pinned checkpoint; probabilities in [0, 1].
- Arms, students exactly as R4:
  - **st-posonly:** on the e-ophtha pool, every pixel with p < 0.5 is ignore; positive supervision only; background
    from the DDR half of each batch (DDR train, reused from `r1_out`, read-only).
  - **st-none:** R1's encoding (comparator).
  - **teacher:** no adaptation (comparator, no training).
- Each trained student and the teacher are scored on the e-ophtha test half and on DDR test (225, from `r1_out`).

## 5. Confirmatory hypotheses (e-ophtha test half, EX only, per-image AP, seed mean per image, one-sided, Holm over 2)
- **H-S2a (the confirmation):** st-posonly beats the teacher.
- **H-S2b:** st-posonly beats st-none.
- Supported when the Holm-adjusted one-sided Wilcoxon signed-rank p (zero differences dropped) is below 0.05 AND the
  case-bootstrap 95 % CI of the mean paired difference (2000 resamples, seed 12345) lies above 0.
- Pre-stated outcome reading:
  - H-S2a supported: the R4 exudate result replicates on an independent domain. This is the chapter's headline.
  - H-S2a not supported but H-S2b supported: abstention still beats self-training, but the gain over the teacher does
    not transfer; the chapter reports a domain-specific gain.
  - neither supported: the R4 gain does not transfer; the chapter reports R4 as IDRiD-specific and keeps the negative
    chain as its main result.
- Destabilisation rule, as R4: an arm whose e-ophtha or DDR-test EX AP is more than 0.05 below the teacher's is
  reported as destabilised.

## 6. Descriptive
- Pooled AP with case bootstrap; lesion F1 and the granularity-controlled F1 on e-ophtha test; the IDRiD st-posonly
  result beside the e-ophtha one; pseudo-label quality on the e-ophtha pool (labels read for measurement only);
  the share of true EX pixels the teacher scores below 0.1 on e-ophtha, beside IDRiD's 0.42.

## 7. Integrity
Package MANIFEST; R1 teachers and code pinned; `r1_out` read-only and checked unchanged; probabilities in [0, 1];
students from their pinned own-seed teacher; no `--limit` in real runs; e-ophtha image counts equal S2-0's inventory;
DDR test 225. e-ophtha goes in its own new folder; nothing in it is executed; the inventory and preprocessing read it
only as data.

## 8. Changes
The locked file is never edited. Corrections go in amendments.
