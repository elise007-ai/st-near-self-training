# PREREG_R6 (DRAFT 2, NOT LOCKED): baselines, fair thresholds, a third exudate set, pooling, a second backbone

Status: draft 2, 2026-11-18. Nothing in R6 has been built or run. Binding only when copied to `PREREG/PREREG_R6.md`
with its sha256 in `PREREG/PREREG_R6.md.sha256`.
History: draft 1 (`PREREG/PREREG_R6_DRAFT.md`, sha256 e9b15a63...b442) was written on 2026-11-17, before the R5 F-1
return was read; its hash was checked unchanged when that return was read (D-48). Draft 2 changes only §2 (HEI-MED,
filled in from the dataset's own repository on 2026-11-18) and adds §1's resolution. Every other section is draft
1's text, unchanged.

## 1. Which method R6 tests (fixed in draft 1, before R5 was read)
- **M = st-near** (f* = 1/128) if H-R5a, H-R5b and H-R5c are all supported.
- **Otherwise M = st-posonly**, and the chapter is reported as a scope study. R6 then asks whether st-posonly's
  fundus gain holds against baselines and on fresh data. It does not claim a fix.
- The rule reads only the R5 verdict lines. No other R5 number may change anything below.
- **Resolution (D-48):** H-R5a, H-R5b and H-R5c are all supported, so **M = st-near**, f* = 1/128 (R = 8 px at
  1024 px).

## 2. R6-0: HEI-MED inventory (CPU, ground truth only, no model)
- **Source:** HEI-MED (Giancardo et al., Medical Image Analysis 16(1):216-226, 2012), github.com/lgiancaUTH/HEI-MED,
  folder `DMED/`. Per image `(<id>).jpg` (fundus), `(<id>).map.gz` (lesion label map), `(<id>).GND` (lesion list),
  `(<id>).meta` (patient metadata), `(<id>)_vess.png` (machine-segmented vessels, not used). README: 169 images.
- **Terms (README):** "The HEI-MED can be used exclusevely for non-commercial research purposes." Publications must
  cite Giancardo et al. 2012. The access code is "for research purposes only and all the authors must be
  acknowledged". The thesis and a research paper are non-commercial research. The dataset is not redistributed:
  returns hold metrics and at most n_check example maps, as every earlier return. **The user confirms these terms
  before download.**
- **Label map, decoded as the dataset's own `Dmed.getGT`:** gunzip; three 32-bit integers (header; values 2 and 3
  are the dimensions); then value2 x value3 32-bit integers, stored row-major (MATLAB reads them column-major and
  transposes). 0 = background; k > 0 = blob k, described by line k of the `.GND` blob list. Byte order: little-endian,
  checked by the inventory against the `.jpg` size (STOP if the decoded size differs from the image in either
  byte order).
- **Exudate mask (EX bit):** pixels whose blob label matches "exudate" (case-insensitive) in the `.GND` list. The
  inventory reports every distinct blob label and its pixel count. Two examples read on 2026-11-18 list only
  "Exudate 1". An image without a `.map.gz` file is healthy (all zeros), as `Dmed.getGT` treats it.
- **Annotation caveat, stated in advance:** the README says the annotations include "cotton wool spots, drusens or
  clearly visible fluid" and make "no distinction between hard and soft exudates". HEI-MED's EX mask is therefore
  broader than IDRiD's and e-ophtha's hard-exudate masks. This mismatch works against every arm equally and is
  reported with the result.
- **Unit:** the `.meta` files hold no patient ID or eye field, but they hold date of birth, gender and race. Unit =
  the patient key (DOB, gender, race); images sharing it are treated as one patient (most likely both eyes). The
  inventory reports how many keys hold more than one image.
- **Split:** pool and test by patient key, sha256("12345:" + key), alternating in hash order, as stage 2's split.
- **Preprocessing:** exactly as R1 (`r1_core.crop_resize`, 1024 px, EX bit only).
- **Abort R6-A0:** no label map can be decoded, no blob is labelled as exudate, or fewer than 20 test images hold
  exudates. R6 then runs without HEI-MED (§9).

## 3. Arms (students exactly as R4 and stage 2 unless stated)
All students: init from the same-seed teacher, 6 000 iterations at 1e-4, torch seed = seed + 100, half of each
batch from the pool, 3 seeds. Teachers: the pinned R1 teachers on fundus; R5's vendorA teachers on M&Ms.
- **M** (§1).
- **st-none** (R1's rule) and the **teacher**, as comparators.
- **B1, nnPU** (Kiryo et al., NeurIPS 2017), pixel-wise on the pool half. Positives: teacher q >= 128.
  Unlabelled: all other pool pixels. Class prior pi per channel = mean teacher p over the pool pixels of that
  channel (label-free). Non-negative risk with beta = 0, gamma = 1 (the paper's defaults). The labelled half and
  the loss on it are unchanged.
- **B2, CBST-style** (Zou et al., ECCV 2018), one round, per channel, thresholds computed over all pool pixels of
  that channel and seed:
  - label: p at or above t_fg, the 80th percentile of p over pool pixels with p >= 0.5 (the most confident 20 % of
    foreground pixels);
  - background: p below t_bg, the 20th percentile of p over pool pixels with p < 0.5 (the most confident 20 % of
    background pixels);
  - ignore: every other pixel, including those with 0.5 <= p < t_fg.
  The 20 % share is CBST's starting portion, fixed here. This is a single-round simplification of CBST, named as
  such.
- **B3, uncertainty-filtered (UPL-style)** (after Wu et al., 2023). Teacher uncertainty = standard deviation of p
  over 4 flips (none, horizontal, vertical, both). Label q >= 128 and background q < 128 as R1, but pixels with
  uncertainty above the pool median of that channel are ignore. Named as an adaptation, not a reproduction.
- The constants in B1 to B3 are the papers' defaults or fixed here. None is tuned.

## 4. Datasets and what each arm runs on
- **Fundus EX:** IDRiD (R1 pool and test), e-ophtha (stage 2 pool and test), HEI-MED (R6-0 split).
  Arms: B1, B2, B3 on all three; M and st-none on HEI-MED (they exist already on IDRiD and e-ophtha).
- **M&Ms:** vendorA target (R5's roles and teachers). Arms: B1, B2, B3.
- **Second backbone (descriptive, §7):** IDRiD only.

## 5. Fair thresholds (item 2)
- For every arm, the binarisation threshold t is chosen on the labelled source validation set: DDR valid for
  fundus, R5's source validation cases for M&Ms. t maximises mean per-image Dice over t in {0.05, 0.10, ..., 0.95}.
  Ties: the t closest to 0.5.
- Each arm is then scored on the target test at its own t. This removes the advantage any arm gets from being
  calibrated near 0.5.
- Inference on the source validation set is added for every arm, teacher included (minutes of GPU).

## 6. Hypotheses and tests (Holm over 6)
Primary test set: HEI-MED test, never read before. Endpoint: per-image EX pixel AP over the test images holding
EX, seed mean per image; one-sided Wilcoxon signed-rank, zero differences dropped; case bootstrap of the mean
difference (2000 resamples, seed 12345). Supported when p_Holm < 0.05 AND the CI lies above 0.
- **H-R6a:** M > teacher (HEI-MED, AP).
- **H-R6b:** M > st-none (HEI-MED, AP).
- **H-R6c:** M > B1 nnPU (HEI-MED, AP).
- **H-R6d:** M > B2 CBST-style (HEI-MED, AP).
- **H-R6e:** M > B3 UPL-style (HEI-MED, AP).
- **H-R6f:** M > teacher on per-image Dice at each arm's own fair threshold (§5), HEI-MED test images holding EX.

Pre-stated reading:
- H-R6a and H-R6c to H-R6e supported: M beats the teacher and the three baselines on fresh data.
- H-R6a supported, some of H-R6c to H-R6e not: M helps, but is not better than every standard baseline; the chapter
  says which.
- H-R6a not supported: the fundus gain does not reach a third dataset; the chapter reports it as dataset-dependent.
- H-R6f decides whether the gain survives a fair threshold. If not, the chapter states that M improves ranking,
  not masks at a fixed operating point.

## 7. Pooling and the second backbone (descriptive, not in the Holm family)
- **Pooled fundus estimate (item 5):** M - teacher and M - each baseline, per-image AP, over IDRiD, e-ophtha and
  HEI-MED. Inverse-variance fixed-effect mean of the three dataset means (variance from each dataset's case
  bootstrap), with a dataset-stratified case bootstrap CI and the I-squared heterogeneity. IDRiD and e-ophtha test
  sets have been read before for M; the chapter says so and treats the pooled estimate as descriptive.
- **M&Ms baselines:** B1 to B3 against st-none on vendorA (Dice, NSD@5), with the R5 non-inferiority margin
  reported, not tested.
- **Second backbone (item 6):** torchvision DeepLabV3 with a ResNet-50 encoder, trained from scratch (no pretrained
  weights, so no download), 3 seeds, R1's teacher schedule on DDR, then st-none and M on IDRiD. Endpoint as R1.
  Reported as a check that the sign of M - st-none does not depend on the U-Net. If torchvision's model is not
  available in the server environment, this item is dropped and reported as not run.

## 8. Integrity
As R4, stage 2, stage 3 and R5: package MANIFEST; data pinned by manifests; every teacher and student checkpoint
sha256-recorded; students from their own-seed teacher; probabilities in [0, 1]; no `--limit`; earlier output
folders read-only and checked unchanged; pseudo-labels of every new arm recomputed locally from returned check
dumps; analysis written and tested on synthetic data before the return.

## 9. If HEI-MED is not usable
The primary test set becomes the pooled IDRiD and e-ophtha tests for the new arms only (B1 to B3 have never been
scored there). H-R6a and H-R6b are dropped (M was already tested there) and Holm runs over 4. The chapter states that
no fresh fundus set was available.

## 10. Seeds and compute
Seeds 0, 1, 2; students torch seed = seed + 100; split seed 12345. R6-0: CPU, minutes. Fundus students: 3 baselines
x 3 datasets x 3 seeds plus M and st-none on HEI-MED = 33 runs of about 0.4 h. M&Ms baselines: 9 runs of about
0.13 h. Validation inference for §5: under 1 h. Second backbone: 3 teachers of about 1.3 h and 6 students of about
0.4 h. In all about 20 GPU hours, about 10 hours of wall time on two GPUs.

## 11. Changes
The locked file is never edited. Corrections go in amendments.
