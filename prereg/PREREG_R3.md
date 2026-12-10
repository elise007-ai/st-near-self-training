# PREREG_R3 (DRAFT, NOT LOCKED): a signal outside the teacher's own confidence

Status: draft 2026-11-15. Nothing in R3 has been built or run. Binding only when copied to `PREREG/PREREG_R3.md`
with its sha256 in `PREREG/PREREG_R3.md.sha256`. Two steps, each gated: R3-0 (inference only) and R3-1 (students).

## 1. Known before this draft (D-17, D-20, D-23)
- Stage 0: ignoring the true lesion pixels that R1 taught as background beats R1's unfiltered student and, for EX,
  the teacher. The gain exists, but only with target labels.
- Stage 1: on the IDRiD pool, 42 % of true EX pixels (HE 53 %, MA 68 %) get teacher p < 0.1. Only 3.6 % fall in
  [0.1, 0.5). The missed lesions are confidently wrong, so no rule based on the teacher's confidence can find them.
- Hypothesis formed after reading those results: the confident misses come from the domain shift in image statistics,
  which reaches the model through its batch-normalisation statistics (R1's U-Net has BatchNorm in every block and
  runs in eval mode with DDR statistics). A signal that changes the model's view of IDRiD images may recover them.
- Prior work, to be cited. None of these methods is new:
  - AdaBN: re-estimating BN statistics on the target domain (Li et al., Pattern Recognition 2018);
  - test-time adaptation through BN (TENT, Wang et al., ICLR 2021);
  - test-time augmentation;
  - ensembles.
  The contribution tested here is narrower. Do they repair the specific pseudo-label error measured in stages 0 and 1,
  and does repairing it turn self-training into a gain?
- The IDRiD test set has been read three times. Every IDRiD result in R3 selects; confirmation is stage 2 (e-ophtha
  EX, not touched by any result).

## 2. Signals (all from the three R1 teachers, sha256-pinned; no training in R3-0)
- **adabn:** the same-seed teacher with every BatchNorm layer's running mean and variance re-estimated on the 54
  IDRiD pool images. Settings: momentum None (cumulative average), one pass, full 1024 images, no gradients, weights
  unchanged. The IDRiD test images are never used for the statistics.
- **tta:** the same-seed teacher, mean probability over the 8 views of the dihedral group (4 rotations × flip), each
  mapped back. These are the same flips and rotations as R1's training augmentation.
- **ens:** the mean probability of the three R1 teachers (one map, used for every seed).
- **adabn+tta:** adabn with tta.

## 3. R3-0: does any signal recover the confident misses? (pool labels used for measurement only)
For each signal and seed, on the IDRiD pool, per lesion type, pixels pooled over images:
- recovery = share of true lesion pixels with teacher p < 0.1 that the signal puts at p >= 0.5;
- label precision = share of pixels with signal p >= 0.5 that are true lesion pixels, against the teacher's value;
- pooled pixel AP of the signal against the teacher's.
Also reported: the same quantities on DDR valid (no shift), as a check that adabn and tta do not damage the source
domain.
**Gate G-R3, fixed now.** A signal passes if, for EX or HE, seed-mean recovery >= 0.10 AND seed-mean label precision
>= teacher label precision − 0.05.
- The passing signal with the largest EX recovery goes to R3-1. Ties go to the one with fewer forward passes, in
  the order adabn, ens, tta, adabn+tta.
- If no signal passes, R3 stops at R3-0. The chapter then reports that none of these standard signals recovers the
  confident misses.
The pool labels are used only for this measurement and gate, never to build any pseudo-label.

## 4. R3-1 (only if G-R3 passes): students and test-time results on IDRiD
Pseudo-labels from the selected signal S: label if S p >= 0.5, ignore if 0.1 <= S p < 0.5, background below. This is
stage 1's band rule applied to S instead of the teacher. Students exactly as R1, stage 0 and stage 1: R1 config,
6 000 iterations, init from the same-seed teacher, torch seed = seed + 100, half of each batch from the pool.
- **st-S:** the student on S's pseudo-labels.
- **tt-S (no training):** S itself applied to IDRiD test. For adabn, this uses the pool statistics.
Comparators: the teacher and R1 st-none (R1 return), st-band (stage 1 return).
Hypotheses (IDRiD test, EX and HE, per-image AP over images holding the lesion, seed mean per image, one-sided, Holm
over 6):
- **H-R3a:** st-S beats R1 st-none.
- **H-R3b:** st-S beats the teacher.
- **H-R3c:** tt-S beats the teacher.
Supported when the Holm-adjusted one-sided Wilcoxon signed-rank p (zero differences dropped) is below 0.05 AND the
case-bootstrap 95 % CI of the mean paired difference (2000 resamples, seed 12345) lies above 0.
Carry-forward to stage 2 (e-ophtha), fixed now: st-S if H-R3b holds for EX or HE; else tt-S if H-R3c holds; else
none. Descriptive: DDR test of st-S and tt-S, MA, pseudo-label quality on the pool, gap closed against stage 0's
recall_oracle.

## 5. Integrity
Package MANIFEST; R1 teachers and code pinned; `r1_out` read-only and checked unchanged. adabn checks:
- the re-estimated statistics are finite;
- every weight tensor is byte-identical to the teacher's;
- a re-run of the statistics estimation reproduces them.
tta: the identity view equals the plain teacher's prediction within 1e-6. Probabilities in [0, 1]. Students start
from their pinned own-seed teacher. Local refit of nothing (no fitted selector); the gate is recomputed locally from
the returned per-image counts.

## 6. Compute
R3-0: inference only, about 1 GPU hour (tta and adabn+tta are 8 views; ens reuses R1 dumps). R3-1: 3 students and
inference, about 1.5 GPU hours.

## 7. Changes
The locked file is never edited. Corrections go in amendments.
