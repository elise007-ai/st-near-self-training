# PREREG_R4 (DRAFT, NOT LOCKED): abstaining on the target background

Status: draft 2026-11-16. Nothing in R4 has been built or run. Binding only when copied to `PREREG/PREREG_R4.md`
with its sha256 in `PREREG/PREREG_R4.md.sha256`. Proposal: `DOCS/PROPOSAL_R4.md` (sha256 4ad3fd42...eb3e), which
fixed the two arms and the gate values before this draft. The detector recipe and its constants (§3) are fixed here
for the first time, before any R4 output exists.

## 1. Known before this draft (D-20, D-23, D-26)
- Stage 0: the harm of self-training on IDRiD comes from true lesion pixels that the teacher scores below 0.1 and
  that are taught as background. Ignoring exactly those pixels (with labels) beats R1's unfiltered student for EX
  (+0.027) and HE (+0.014) and beats the teacher for EX (+0.013). Labelling them beats the teacher by +0.083.
- Stage 1 and R3-0: nothing derived from the teacher finds those pixels. Confidence bands, sub-threshold
  components, BatchNorm adaptation, test-time augmentation and a three-teacher ensemble recover at most 3.5 % of
  them. The three teachers miss the same pixels.
- Hypothesis formed after those results: a label-free rule cannot find the missed pixels, but it can stop teaching
  them as background. The question is how much target background a student can afford not to see.
- IDRiD test has been read three times. R4 selects a method; confirmation is stage 2 (e-ophtha EX, untouched).

## 2. Inputs (read-only, as stages 0, 1 and R3-0)
- The three R1 teachers (sha256 pinned as in `PREREG_R2S0.md` §2), R1's preprocessed 1024 px images and packed
  labels, the teachers' probability dumps on the IDRiD pool and DDR valid, and R1's stored 'none' pseudo-labels.
  R1 code pinned unchanged (`r1_core.py`, `r1_torch.py`, `r1_config.json`).
- G0 as before: R1's stored 'none' pseudo-labels recomputed byte for byte before anything else.
- Comparators from the adjudicated returns, checked against their MANIFESTs: teacher and st-none (R1), st-band
  (stage 1), st-recall_oracle and st-truelabel (stage 0).

## 3. Arms
Students exactly as R1, stage 0 and stage 1: R1 config, 6 000 iterations, init from the same-seed teacher, torch
seed = seed + 100, half of each batch from the IDRiD pool. Pseudo-labels in the R1 packed format (label bits, ignore
bits). In every arm the label is p >= 0.5 and nothing above 0.5 is filtered; label and ignore pixels are disjoint by
construction because every ignore pixel has p < 0.5.
- **st-posonly:** on the pool images, every pixel with p < 0.5 is ignore, in every channel. The pool contributes
  positive supervision only. No parameter.
- **st-cand:** ignore = stage 1's band (0.1 <= p < 0.5) OR (candidate mask AND p < 0.5), per channel. Background:
  the rest. The candidate mask comes from the image alone, never from the teacher or from any label of the pool:
  1. g = green channel of the 1024 x 1024 preprocessed image (uint8).
  2. fundus = (max over RGB after a 5 x 5 median filter) > 10, as R1 §2, then binary erosion with the 4-connected
     cross, 15 iterations.
  3. background b = block mean of g over 4 x 4 blocks (256 x 256), median filter of size 13 (scipy.ndimage,
     mode reflect), upsampled by repeating each value 4 x 4, then a uniform filter of size 9 in float64, rounded to
     the nearest integer (uint8 range).
  4. bright residual r_b = g - b, dark residual r_d = b - g, both int16, set to -256 outside the fundus.
  5. thresholds t_b and t_d, fitted on DDR valid only (source labels), pixels pooled over its 149 images: the
     smallest integer t such that the share of non-lesion fundus pixels with residual >= t is at most B = 0.15.
     Non-lesion means no bit set in the packed label.
  6. bright mask = r_b >= t_b, applied to the EX and SE channels; dark mask = r_d >= t_d, applied to the HE and MA
     channels.
  All constants (erosion 15, block 4, median 13, uniform 9, B = 0.15) are fixed here and not tuned on any output.

## 4. R4-0 (CPU on the server, no model): gate and convention check
Pool labels are read here for measurement only; no pseudo-label uses them.
- For each seed, pixels pooled over the 54 pool images, then the seed mean: coverage = share of true lesion pixels
  with teacher p < 0.1 that lie inside the arm's ignore set; cost = share of non-lesion fundus pixels that lie inside
  it. Reported per lesion type for both arms (st-posonly has coverage 1 and cost 1 by construction). The same on
  DDR valid (there the cost of the mask equals B up to the integer threshold, as a check).
- **Gate G-R4, fixed now:** st-cand runs only if, for EX, seed-mean coverage >= 0.40 AND seed-mean cost <= 0.20.
  If it fails, st-cand is dropped and st-posonly runs alone. st-posonly has no gate.
- Convention check (descriptive, either way): the 4-connected components of each pool label channel, split into
  fully missed (no pixel with teacher p >= 0.5) and partly detected; for both groups and for all labelled components
  of DDR valid: count, median area, share of components with area <= 16 px and <= 64 px, and mean bright or dark
  residual (contrast). Pre-stated reading: if the pool's fully missed EX components have a median area below the
  25th percentile of DDR valid's labelled EX component areas, the annotation-convention interpretation of D-26 is
  supported descriptively. This is not a hypothesis test.

## 5. R4-1 (GPU, about 2.5 hours): 3 seeds x 2 arms (or x 1 if G-R4 fails)
Every student is inferred on IDRiD test (27) and DDR test (225).
- Confirmatory on EX only. HE's stage 0 ceiling over the teacher was +0.006, out of reach on 27 images; HE and MA
  are descriptive.
- Primary endpoint: per-image pixel AP on IDRiD test over the images holding EX, seed mean per image (as R1 §5).
- Hypotheses, one-sided, Holm over 6 (over 3 if st-cand is dropped), for each arm A in {st-posonly, st-cand}:
  - **H-R4a:** A beats R1's st-none.
  - **H-R4b:** A beats stage 1's st-band (abstaining beyond the band adds value).
  - **H-R4c:** A beats the teacher.
  Supported when the Holm-adjusted one-sided Wilcoxon signed-rank p (zero differences dropped) is below 0.05 AND
  the case-bootstrap 95 % CI of the mean paired difference (2000 resamples, seed 12345) lies above 0.
- Expected effect, stated now: against st-none both arms are likely positive. Against the teacher the stage 0
  ceiling is +0.013; a method may reach +0.005 to +0.010, probably not significant on 27 images. st-posonly may
  exceed the ceiling (a positive bias on the target where recall is the problem) or fall below it (precision loss).
- Destabilisation rule, fixed now: an arm whose seed-mean per-image EX AP on DDR test is more than 0.05 below the
  teacher's (0.617 in R1) is reported as destabilised and is not carried forward, whatever its IDRiD result. Its
  hypotheses are still reported.
- Carry-forward to stage 2 (e-ophtha): the arm for which H-R4c holds; if both, the larger mean difference against
  the teacher; if neither, none. R4 selects; it confirms nothing.

## 6. Descriptive
- Gap closed on IDRiD test: (A - st-none) / (st-recall_oracle - st-none) and (A - st-none) / (st-truelabel - st-none),
  case bootstrap.
- Pseudo-label quality on the pool (labels read here only): true lesion pixels as label / ignore / background,
  false pixels as label / ignore, share of fundus background ignored, per arm and lesion type.
- HE and MA for every comparison; DDR test of every arm; pooled AP with case bootstrap.

## 7. Integrity
Package MANIFEST; R1 pins; `r1_out` read-only and checked unchanged; G0; students from their pinned own-seed
teacher; each inference on its run's checkpoint; probabilities in [0, 1]; no `--limit` in real runs; 27 and 225
images. Thresholds t_b and t_d refitted locally from the returned DDR-valid residual histograms of non-lesion fundus
pixels (exact integer agreement). For 2 pool images: image, label, fundus mask, both masks, teacher dumps and both
arms' pseudo-labels returned, and recomputed locally byte for byte with the shipped code. Coverage and cost
recomputed locally from the returned per-image counts; the gate recomputed.

## 8. Compute
R4-0: CPU, minutes (block-mean median filtering of 203 images). R4-1: up to 6 students of about 25 minutes plus
inference, about 2.5 GPU hours.

## 9. Changes
The locked file is never edited. Corrections go in amendments.
