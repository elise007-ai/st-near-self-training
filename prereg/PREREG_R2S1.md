# PREREG_R2S1 (DRAFT, NOT LOCKED): stage 1 of plan R2 — finding the missed lesions without labels

Status: draft 2026-11-15. Nothing in stage 1 has been built or run. Binding only when copied to
`PREREG/PREREG_R2S1.md` with its sha256 in `PREREG/PREREG_R2S1.md.sha256`. Plan: `PREREG/PLAN_R2_STAGES.md`.

## 1. Known before this draft
- Stage 0 (`DOCS/ADJUDICATION_R2S0.md`, D-20): ignoring the true lesion pixels that R1 taught as background beats
  R1's unfiltered student (EX +0.027, HE +0.014) and, for EX, the teacher (+0.013). Removing false components as
  well adds nothing. That oracle used target labels.
- Fixed before stage 0 returned, in `PREREG/PREREG_R2_DRAFT.md` (sha256 e43e1468...da62, written 2026-11-15
  before the stage 0 package existed): the ignore band [0.1, 0.5) and its 0.25 sensitivity variant. These values are
  kept unchanged here, so they were not tuned on any stage 0 or IDRiD output.
- The IDRiD test set has been read twice (R1, stage 0). Stage 1 therefore selects the method; it confirms nothing.
  Confirmation is stage 2 (e-ophtha EX, not touched by any result).

## 2. Inputs (read-only, as stage 0)
- The three R1 teachers (sha256 pinned as in `PREREG_R2S0.md` §2), R1's preprocessed images, and their probability
  dumps on DDR valid and the IDRiD pool. R1 code pinned unchanged (`r1_core.py`, `r1_torch.py`, `r1_config.json`).
- G0 as stage 0: R1's stored 'none' pseudo-labels recomputed byte for byte before anything else.
- Comparators read from the adjudicated returns: teacher and st-none (R1), st-recall_oracle (stage 0).

## 3. Arms (students exactly as R1 and stage 0: R1 config, 6 000 iterations, init from the same-seed teacher,
torch seed = seed + 100, half of each batch from the IDRiD pool). No arm filters components above 0.5.
- **st-band (simple method):** pixels with p in [0.1, 0.5) become ignore; below 0.1 is background; at or above 0.5
  is label, as in R1.
- **st-acp (asymmetric component pseudo-labels, the proposed method):** st-band, plus a component step below the
  threshold.
  - Candidates are the 4-connected components of p >= 0.1 whose maximum is below 0.5 (isolated sub-threshold
    blobs). Sub-threshold pixels attached to a confident component stay ignore, as in st-band.
  - Each candidate is scored by a selector: the P1/R1 L2 logistic regression (Newton, L2 1.0, intercept free) on
    R1's features, computed over the candidates of the image (own_mean_prob, own_max_prob, log_area,
    size_rel_largest, dist_to_largest, n_components) plus dist_to_confident, the distance in pixels to the nearest
    pixel with p >= 0.5 (capped at 1024 when none exists).
  - The selector is fitted on DDR valid only (source labels), per lesion type, seeds pooled. A candidate's label is
    1 if it overlaps the ground truth by at least 1 pixel.
  - Promotion rule, fixed now: a candidate becomes a label when its score is at least tau. tau is the smallest value
    on the grid 0.05, 0.10, ..., 0.95 at which the lesion precision of promoted candidates on DDR valid is at least
    the lesion precision of the confident components (p >= 0.5) on DDR valid. Promoted labels are thus held to the
    reliability of the labels R1 already used. Candidates below tau stay ignore.
  - A2-S1: if DDR valid holds fewer than 50 true or 50 false candidates for a lesion type, or no grid value meets the
    rule, st-acp equals st-band for that lesion type and its hypotheses are reported as not testable.
- **st-band25 (descriptive):** as st-band with the band [0.25, 0.5).

## 4. Hypotheses (IDRiD test, EX and HE, one-sided, Holm over 6)
Primary endpoint: per-image pixel AP over the images that hold the lesion, seed mean per image (as R1 §5).
- **H-S1a:** st-band beats R1's st-none.
- **H-S1b:** st-acp beats st-band (the component step adds value).
- **H-S1c:** st-acp beats the teacher (an improvement on the starting model).
- Supported when the Holm-adjusted one-sided Wilcoxon signed-rank p (zero differences dropped) is below 0.05 AND the
  case-bootstrap 95 % CI of the mean paired difference (2000 resamples, seed 12345) lies above 0.

## 5. Which method goes to stages 2 and 3 (fixed now)
- st-acp if H-S1b holds for EX or HE.
- Otherwise st-band if H-S1a holds for EX or HE.
- Otherwise plan R2 stops: no label-free method captured the stage 0 gain.
H-S1c does not decide the carry-forward. It is reported as the IDRiD answer to "does it beat the starting model".

## 6. Descriptive
- Gap closed per arm: (arm − st-none) / (st-recall_oracle − st-none), with case bootstrap.
- Pseudo-label quality on the pool (labels read here only): true lesion pixels as label / ignore / background, false
  pixels as label / ignore; promoted-candidate lesion precision on the pool against its DDR-valid value.
- st-band25; MA; DDR test of every new student; pooled AP with case bootstrap.

## 7. Integrity
As stage 0 §7, plus: the selector and tau are refitted locally from the returned DDR-valid candidate tables (tau
equal, coefficients within 1e-6), and the promoted components are recomputed for 5 pool images per seed.

## 8. Compute
9 students (3 arms × 3 seeds) of about 25 min plus inference: about 4 GPU hours. Candidate tables and pseudo-labels
are CPU work.

## 9. Changes
The locked file is never edited. Corrections go in amendments.
