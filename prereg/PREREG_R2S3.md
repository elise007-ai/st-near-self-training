# PREREG_R2S3 (DRAFT, NOT LOCKED): stage 3 — does st-posonly do no harm when each image holds one object?

Status: draft 2026-11-16. Nothing in stage 3 has been built or run. Binding only when copied to
`PREREG/PREREG_R2S3.md` with its sha256 in `PREREG/PREREG_R2S3.md.sha256`. Plan: `PREREG/PLAN_R2_STAGES.md`.
Two steps, each gated: S3-0 (CPU inventory, no model) and S3-1 (teachers and students).

## 1. Why stage 3, and what is predicted
- R4 (D-30) and stage 2 (D-35): st-posonly (on the target images every pixel the teacher scores below 0.5 is ignore;
  background is taught from the source half of each batch only) beats the teacher on IDRiD and e-ophtha exudates.
  The mechanism (stage 0): many small lesions per image, confidently missed by the teacher and taught as background.
- M&Ms is the opposite regime: one compact component per structure (LV, MYO, RV) and a background that dominates
  the image. Prediction, stated now: **no gain and no harm** of st-posonly against R1-style self-training (st-none).
  The real risk is harm: with no target background taught, the student may over-segment.
- Numbers from stage 3 are a separate experiment. They are never compared with the P1 tables (different models,
  protocol and splits).

## 2. Data (facts known before this draft)
- On the server under the SynFoC data root, `mnms/vendor{A,B,C,D}/{train,test}/{image,mask}/*.png` (S²BC-T release
  v6 `MNMSSegmentation`): grayscale images; RGB masks where channel n == 255 marks class n + 1 (three structures).
- P1 evaluated 135, 161, 67 and 69 images per vendor (its evaluation half, D-10); nothing else from P1 is used.
- **Target vendor, fixed now by a stated rule:** the vendor with the most images in P1's evaluation half,
  vendorB. Source vendors: A, C, D.
- Roles: teacher training on the source vendors' `train` folders, minus a source validation set (10 % of source
  cases, split seed 12345 at case level) for checkpoint selection; unlabelled pool = vendorB `train`; test =
  vendorB `test`. The dataset's own train/test folders are used as they are.

## 3. S3-0: inventory (CPU, ground truth only, no model)
Reports per vendor and folder: image count, image sizes, mask encoding (channels 0/255 only, mutually exclusive),
per-structure presence, and whether file names carry a case identifier (a prefix shared across slices). Fixes:
- the case unit: the shared prefix if one exists, else the image;
- that no case of vendorB appears in both `train` and `test` (if one does, STOP: the folders are not case-disjoint
  and stage 3 is reported as not runnable as designed);
- the source validation cases (sha256("12345:" + case), smallest 10 % by hash).
Abort S3-A0: fewer than 20 test cases in vendorB `test`.

## 4. S3-1 (GPU, only if S3-0 passes)
- Model and schedule as R1 wherever they apply: the R1 U-Net (base 32), BCE + soft Dice per channel, AdamW; three
  output channels used (LV, MYO, RV), the fourth unused and empty; the grayscale image replicated to three channels.
  Images resized to 288 x 288 (SynFoC's size for M&Ms), training crops 256, batch 8.
- Teachers: 3 seeds, 20 000 iterations at 3e-4 with 500 warm-up, checkpoint by mean pooled AP over the three
  structures on the source validation set.
- Students exactly as R4 and stage 2: init from the same-seed teacher, 6 000 iterations at 1e-4, torch seed = seed
  + 100, half of each batch from the pool. Arms: **st-none** (R1 rule: label p >= 0.5, no ignore) and
  **st-posonly** (label p >= 0.5, ignore p < 0.5). Comparator without training: the teacher.

## 5. Endpoints and test (vendorB test)
- Per-case score: the masks at p >= 0.5 per structure, scored with the pinned P1 `metric_family.score_pair` (Dice;
  NSD at tau = 5 px); a structure empty in both prediction and ground truth scores 1. Mean over the three
  structures, mean over the case's slices, seed mean per case.
- **Non-inferiority, margin delta = 0.01**, fixed now: H-S3D (Dice) and H-S3N (NSD@5): st-posonly is not worse than
  st-none by more than delta. Supported when the one-sided Wilcoxon signed-rank test of (d + delta) > 0, with d the
  paired per-case difference st-posonly − st-none (zero values dropped), has Holm-adjusted p below 0.05 over the two
  endpoints AND the case-bootstrap 95 % CI of the mean d (2000 resamples, seed 12345) has its lower bound above
  −delta.
- Pre-stated reading: both supported -> the method does no harm in the one-object regime; either not supported ->
  the method carries a cost when the target background matters, and the chapter states its scope as many-lesion
  images.
- Descriptive: st-posonly and st-none against the teacher; per-structure results; foreground area of the predicted
  masks against the ground truth (over-segmentation check); the source test of each arm (DDR has no analogue here:
  the source test is the source vendors' `test` folders).

## 6. Integrity
Package MANIFEST; data files pinned by an S3-0 manifest; split and case units frozen by S3-0; teacher and student
checkpoints sha256-recorded; students initialised from their own-seed teacher; probabilities in [0, 1]; no
`--limit` in real runs; counts equal S3-0's inventory.

## 7. Compute
S3-0: CPU, minutes. S3-1: 3 teachers (about 1.3 h each, as R1) and 6 students (about 25 min each), about 6 to 7 GPU
hours.

## 8. Changes
The locked file is never edited. Corrections go in amendments.
