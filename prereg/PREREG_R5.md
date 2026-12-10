# PREREG_R5 (DRAFT, NOT LOCKED): does st-near remove the one-object harm and keep the exudate gain?

Status: draft 2026-11-17. Nothing in R5 has been built or run. Binding only when copied to `PREREG/PREREG_R5.md` with
its sha256 in `PREREG/PREREG_R5.md.sha256`. Proposal: `DOCS/PROPOSAL_R5_FIX.md` (the user chose st-near, D-43).

## 1. Background and question
st-posonly beat the teacher on fundus exudates (R4 on IDRiD; stage 2 on e-ophtha). It was worse than st-none on
M&Ms vendorB (stage 3; Dice -0.017, NSD@5 -0.029). Post-hoc diagnosis on that spent test set (D-42): no threshold
rescues it, and it loses background supervision on 99.9 % of the target background. Question: does ignoring low
confidence pixels only near the teacher's own foreground keep the fundus gain and remove the M&Ms harm?

## 2. The arm st-near (fixed here)
- Per channel i and pool image, from the teacher dump q (uint8, q = rint(255 p)):
  - label: q_i >= 128 (as R1 and st-posonly);
  - ignore: q_i < 128 AND Euclidean distance to the nearest pixel with q_i >= 128 at most R
    (scipy `distance_transform_edt` on the prep grid);
  - background: every other pixel.
- A channel with no pixel at q_i >= 128 in that image has no ignore pixels (it is labelled as st-none).
- R = f x image side (fundus 1024 px; M&Ms 288 px). f is chosen in F-0 and is the same for every dataset.
- Packed with `r1_core.encode_pseudo`, as every earlier arm. Label and ignore are disjoint by construction.

## 3. F-0: choose f (CPU, no training; pool labels read for measurement only)
- Grid: f in {1/128, 1/64, 1/32, 1/16, 1/8} (fundus 8, 16, 32, 64, 128 px; M&Ms 2.25, 4.5, 9, 18, 36 px).
- Inputs, read-only on the server: the existing teacher pool dumps and prep labels of R1 (IDRiD train, 54 images),
  stage 2 (e-ophtha pool, 42 images) and stage 3 (vendorB pool, 1 342 slices), three seeds each.
- Measures, as R4 (`r4_core.counts`), pooled per seed then the seed mean:
  - coverage = share of the confident misses (true pixels with q < 26) that fall in the ignore set;
  - cost = share of non-lesion pixels in the ignore set (fundus: inside the R4 fundus mask; M&Ms: all pixels
    outside the three structures).
- **Selection (IDRiD pool, EX only):** f* = the smallest f with coverage >= 0.40 and cost <= 0.20. Both values are
  R4's gate G-R4, unchanged.
- **Abort G-R5:** if no f qualifies, R5 stops and is reported as a failed fix (no GPU step runs).
- e-ophtha and vendorB pool values are descriptive. Reference values from the R4 gate on IDRiD EX: st-posonly
  coverage 1.000, cost 0.999; st-cand coverage 0.590, cost 0.088.

## 4. F-1 (GPU, only if G-R5 passes)
- **(M) M&Ms with vendorA as the target**, sources vendorB, C and D. Cases are A1's 3-digit subjects; roles by the
  S3-0 rule (source validation = smallest 10 % of source train cases by sha256("12345:" + vendor/case)). Counts
  computed from the frozen A1 file list: source train 162 cases / 2 197 slices, source validation 18 / 220,
  source test 45 / 589, pool (vendorA train) 76 / 1 030, test (vendorA test) 19 / 274; vendorA train and test share
  no subject. New teachers (3 seeds) and students st-none, st-posonly and st-near, all exactly as stage 3.
- **(F) e-ophtha:** students st-near (3 seeds) from the pinned R1 teachers on stage 2's e-ophtha pool dumps and prep,
  read-only, exactly as stage 2's students; inferred on e-ophtha test and DDR test. Comparators (teacher, st-none,
  st-posonly) are stage 2's returned scores.

## 5. Hypotheses and test (Holm over 3)
- **H-R5a (M&Ms vendorA, Dice)** and **H-R5b (NSD@5):** st-near is not worse than st-none by more than delta = 0.01.
  Endpoint, test and decision rule exactly as stage 3 §5 (per-case score; one-sided Wilcoxon on d + delta > 0,
  zeros dropped; case bootstrap 2000, seed 12345; supported when p_Holm < 0.05 and CI lower bound > -delta).
- **H-R5c (e-ophtha EX):** st-near beats the teacher. Endpoint, test and decision rule exactly as stage 2's H-S2a
  (per-image AP over test images holding EX, seed mean per image; one-sided Wilcoxon, zeros dropped; supported when
  p_Holm < 0.05 and the case-bootstrap CI lies above 0).
- Pre-stated reading:
  - all three supported: st-near removes the one-object harm and keeps the exudate gain;
  - H-R5a and H-R5b only: the harm is removed but the exudate gain is lost;
  - H-R5c only: the gain is kept but the harm remains;
  - none: the fix fails; the stage 3 scope result stands unchanged.
- Descriptive: st-posonly vs st-none on vendorA (does the stage 3 harm replicate on a second target vendor?); st-near
  vs st-posonly and vs st-none on e-ophtha; predicted over true area on M&Ms; per structure; source tests; the
  destabilisation rule on DDR test (EX AP more than 0.05 below the teacher's); pseudo-label quality on the pools.

## 6. Data use, stated in advance
- f is chosen on the IDRiD pool labels only. No test set is read in F-0.
- vendorB test is not used in R5.
- vendorA test has never been a target. It holds 19 cases, below stage 3's gate of 20; the abort threshold for R5 is
  15 cases, fixed here. Power is lower than stage 3's.
- e-ophtha test is read a second time (it decided H-S2a). This is a pre-registered re-test, weaker than a fresh set;
  the chapter will say so. If the user names a third fundus lesion dataset with pixel masks before this draft is
  locked, it replaces e-ophtha in (F) and H-R5c.

## 7. Integrity
As stage 3 §6 and stage 2 §7: package MANIFEST; data pinned by manifests; teacher and student checkpoints
sha256-recorded; students from their own-seed teacher; probabilities in [0, 1]; no `--limit`; counts equal the
frozen roles; earlier output folders checked unchanged; st-near pseudo-labels recomputed locally from returned check
dumps; F-0 coverage and cost recomputed locally from returned check images.

## 8. Seeds and compute
Seeds 0, 1, 2; students torch seed = seed + 100; split seed 12345. F-0: CPU, minutes. F-1: M&Ms about 2.4 GPU hours
(3 teachers about 0.4 h each and 9 students about 0.13 h each, as stage 3); e-ophtha about 1.2 GPU hours (3 students
about 1 400 s each, as stage 2). About 2 hours of wall time on two GPUs.

## 9. Changes
The locked file is never edited. Corrections go in amendments.
