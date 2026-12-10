# PREREG_E4: is st-near safe on a second compact-lesion target? (DECISIONS T-22, T-23; programme E4)

Status: written 2026-11-28, before any E4 file was built or run. Binding once its sha256 is in
`PREREG/PREREG_E4.md.sha256` and committed. New training under T-17; approved by the user ("yes let's do E2 and E4",
then "Non-inferiority on Dice", 2026-11-28). Thesis-only (T-17 point 4).

## 1. Question and what is predicted
Chapter 5 found that ignoring every low-confidence target pixel (st-posonly) harmed a target with one compact object per
structure (M&Ms vendor B), and that st-near, which ignores only near the teacher's foreground, was not worse than plain
self-training (st-none) on a second cardiac vendor (R5, Section N.7.2). E4 asks whether that safety result holds on a
different modality with one compact lesion per image: skin lesions in dermoscopy (ISIC 2017). The prediction is no harm,
not a gain. Superiority is not tested.

## 2. Known at lock (disclosure)
- From Chapter 5: the R5 result above; st-near's radius f* = 1/128 of the image side (gate G-R5, chosen on the IDRiD
  pool); st-posonly over-segmented on the cardiac target.
- From Chapter 4: the ISIC benchmark of SynFoC has three diagnosis domains (melanoma, seborrheic keratosis, nevus), its
  labelled domain is nevus, and the SynFoC loader reads `<root>/<domain>/<train|test>/image/*.png` with the mask at the
  same path under `mask/`. Its training counts per domain are 300, 204 and 1 098 (loader constants). No E4 model has
  been trained and no ISIC image or mask has been read for E4.
- The per-role counts below are not known at lock. The package computes them on the server by the rule of section 3,
  records them, and stops at the gates of section 3.

## 3. Data and roles (rule fixed here)
- Data root: the server's `ISIC2017` folder used by SynFoC (path passed as `ISIC=`; every file used is hashed into the
  returned data manifest).
- Source domain: nevus. Target domains: melanoma and seborrheic keratosis together.
- Roles: source validation = the 10 % of nevus `train` images with the smallest sha256("12345:" + file name), rounded
  down; source train = the other nevus `train` images; source test = nevus `test`; pool (unlabelled) = melanoma and
  seborrheic keratosis `train`; target test = melanoma and seborrheic keratosis `test`.
- Unit: the image (ISIC images carry no patient identifier).
- Gates, checked before any training (STOP if one fails): every image has its mask; masks hold only the values 0 and
  255; target test >= 50 images; pool >= 50 images; source validation >= 20 images.
- Preprocessing as the SynFoC ISIC loader: RGB image resized to 256 x 256 (Lanczos); mask resized to 256 x 256
  (nearest), lesion = value > 127, packed into label bit 0 (bits 1 to 3 empty).
- Separation of uses: the pool's labels are read only after its pseudo-labels are written, for measurement. Target test
  labels are read only by the inference step (for its per-image metrics) and by the scoring step; no training, no
  checkpoint choice and no other E4 choice uses target test.

## 4. Models and arms (as Chapter 5 R5 on M&Ms, sizes changed only)
- The pinned Chapter 5 trainer `r1_torch_s3.py` (sha256 2ed32274...), unchanged: plain U-Net (base 32), BCE plus soft
  Dice per channel, AdamW, fp16. Images 256 px, training crops 224, batch 8.
- Teachers: 3 seeds (0, 1, 2), trained on source train, 20 000 iterations at 3e-4 with 500 warm-up; checkpoint by pooled
  AP of the lesion channel on source validation, every 1 000 iterations.
- Students, from the same-seed teacher: 6 000 iterations at 1e-4, torch seed = seed + 100, half of each batch from the
  pool with pseudo-labels from the teacher's pool predictions (q = rint(255 p)):
  - **st-none**: label q >= 128, no ignore (comparator);
  - **st-near**: label q >= 128; ignore q < 128 within R = f* x 256 = 2 px of a pixel with q >= 128; background elsewhere;
  - **st-posonly** (descriptive only): label q >= 128; ignore every pixel with q < 128.
- Comparator without training: the teacher.

## 5. Endpoint and test
- Per-image score on target test: the mask at q >= 128 of the lesion channel against the lesion mask, scored with the
  pinned scorer `metric_family.score_pair` (sha256 84411d38...), Dice; a prediction and ground truth both empty scores 1.
  Seed mean per image.
- **H-E4 (confirmatory, one test).** st-near is not worse than st-none by more than delta = 0.01 on target-test Dice.
  d = st-near minus st-none per image. Supported when the one-sided Wilcoxon signed-rank test of (d + delta) > 0, zero
  values dropped, gives p < 0.05 AND the image-bootstrap 95 % interval of the mean d (2 000 resamples, seed 12345) has
  its lower bound above -delta. This is R5's rule for H-R5a, unchanged.
- Pre-stated reading: supported -> st-near's safety is shown on a second compact-object target in a second modality;
  not supported -> the safety result stays limited to the cardiac target, and Chapter 5 says so.
- Descriptive, no correction: the same rule for NSD@5; st-near and st-none against the teacher; st-posonly against
  st-none (does the compact-object harm appear here?); predicted over true lesion area per arm; source test; pseudo-label
  quality on the pool (missed lesion pixels taught as background, ignored, or labelled).

## 6. Validity
- A smoke phase (4 images per role, 20 iterations) runs first. A training run that fails is relaunched once from
  iteration 0; if it fails again its seed is dropped from every arm, H-E4 is read on the remaining seeds with the same
  rule, and this is reported.
- Teacher validity is recorded, not decisive: source-validation pooled AP of each teacher is reported.
- Integrity as Chapter 5 R5 section 7: package MANIFEST; data manifest of every file used; checkpoints sha256-recorded;
  students from their own-seed teacher; probabilities in [0, 1]; no `--limit` in real runs; pseudo-labels and scores of
  returned check images recomputed locally.

## 7. Compute
About 3 teachers x 0.4 h and 9 students x 0.15 h, about 2.5 GPU hours; about 2 hours of wall time on two GPUs.

## 8. Reporting
Every result is reported, supported or not. Ledger rows prefix E4- before any number enters Chapter 5 or Chapter 6.
The locked file is never edited; corrections go in amendments.
