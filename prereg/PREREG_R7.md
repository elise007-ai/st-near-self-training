# PREREG_R7 (DRAFT, NOT LOCKED): controls, ceiling, Mean Teacher, radius, more seeds, fuller metrics

Status: draft 2026-11-19, written after R6-1 was adjudicated (D-55) and the review (D-56), before any R7 data
exist. Binding only when copied to `PREREG/PREREG_R7.md` with its sha256 in `PREREG/PREREG_R7.md.sha256`. Covers
review items 2 to 9 (`DOCS/REVIEW_2026-11-19.md`). Item 1, literature positioning, is a writing task
(`DOCS/LITERATURE_R7_POSITIONING.md`) and has no hypothesis here. The Mean Teacher settings and the AUPR wording
were corrected on 2026-11-19 against that file, before lock: the noise is now on the EMA input only, the ramp lasts
the whole training (it was 0.4 of it), and the AUPR uses the challenge's 33 thresholds but is called IDRiD-style,
because the challenge paper does not state its pooling or area rule.

## 1. Questions
- Is proximity the active ingredient of st-near, or would ignoring the same number of low-confidence pixels
  anywhere work as well? (control)
- How much of the gap between the teacher and a target-supervised model does st-near close? (ceiling)
- Does st-near beat a standard semi-supervised method, Mean Teacher, run on the same data? (baseline)
- Does the result depend on the one radius trained? (radius)
- Do the main effects hold with five seeds? (seeds)

## 2. Data and comparators (unchanged)
Fundus EX targets: IDRiD (R1 pool and test), e-ophtha (stage 2 pool and test), HEI-MED (R6-0 split). Cardiac
target: M&Ms vendorA (R5 roles). All test sets have been read before for other arms. The new arms below have never
been scored on any of them. The chapter states this. Primary test sets: **HEI-MED test** (28 EX images) and
**vendorA test** (19 cases), as in R6 and R5.

## 3. Arms (students exactly as R5 and R6 unless stated: init from the same-seed teacher, 6 000 iterations at 1e-4,
torch seed = seed + 100, half of each batch from the pool)
- **st-rand (control).** Per image and channel, k = number of pixels st-near ignores there. Ignore k pixels drawn
  uniformly without replacement from the low-confidence pixels (q < 128) that lie **farther than R** from every
  teacher-positive pixel, with numpy's default_rng seeded by the first 8 bytes of
  sha256("12345:" + pool + ":" + seed + ":" + stem + ":" + channel). If fewer than k such pixels exist, all of them
  are ignored and the shortfall is recorded. Label q >= 128; background elsewhere. Same count, different place.
- **st-gt (ceiling).** The pool's own ground-truth labels instead of pseudo-labels, no ignore. Same schedule. This
  is the ceiling under this training budget, not the best possible supervised model.
- **st-mt (Mean Teacher).** Settings follow the official UA-MT code without its uncertainty mask (verified
  2026-11-19, `DOCS/LITERATURE_R7_POSITIONING.md` §1). Student initialised from the same-seed teacher; the EMA model
  starts as a copy of the student and is updated after each step with alpha_t = min(1 - 1/(t + 1), 0.99).
  Loss = R1's loss on the labelled half + w(t) x mean squared error between the student's sigmoid outputs on the
  clean pool half and the EMA model's sigmoid outputs on the same images plus noise clamp(N(0, 0.1), -0.2, 0.2);
  no pseudo-labels. w(t) = 0.1 x exp(-5 (1 - min(floor(t/150)/40, 1))^2), so the ramp lasts the whole 6 000
  iterations, as in UA-MT. Sigmoid replaces UA-MT's softmax because our channels are multi-label; this is the only
  change. The student is evaluated, as UA-MT saves the student.
- **st-near at f = 1/64 and f = 1/32 (radius).** Both qualified gate G-R5 (R5 F-0). R = 16 / 32 px fundus,
  4.5 / 9 px M&Ms.
- Existing arms, from earlier returns (seeds 0 to 2): teacher, st-none, st-posonly, st-near (f* = 1/128), B1 nnPU,
  B2 CBST-style, B3 UPL-style.

## 4. Runs
- **Seeds 0 to 2:** st-rand, st-gt, st-mt, st-near-1/64, st-near-1/32 on IDRiD, e-ophtha, HEI-MED and vendorA.
- **Seeds 3 and 4 (more seeds), on the two primary targets only:**
  - new teachers with exactly the earlier schedules: fundus as R1 (DDR), M&Ms as R5 (vendors B, C, D);
  - on HEI-MED and vendorA: every arm above and every existing arm.
  - IDRiD and e-ophtha stay at 3 seeds (descriptive there).
- Every fundus student also predicts DDR valid, and every M&Ms student source validation, for the fair thresholds.
- HEI-MED test inference of teacher, st-none, st-near and st-rand writes probability maps on the server for the
  mechanism analysis (§7); only per-region statistics come back.
- Two jobs per GPU are allowed (four workers on two GPUs); a job that runs out of memory stops the run, which is
  then rerun with fewer workers. Concurrency does not change any job's inputs, seeds or schedule.

## 5. Hypotheses and tests (Holm over 3)
Endpoints as R6 (HEI-MED: per-image EX AP over test images holding EX, seed mean per image over seeds 0 to 4) and
R5 (vendorA: per-case Dice, mean over 3 structures and over the case's slices, seed mean over seeds 0 to 4).
One-sided Wilcoxon signed-rank, zero values dropped; case bootstrap of the mean (2000 resamples, seed 12345).
- **H-R7a (control):** st-near > st-rand on HEI-MED EX AP. Supported when p_Holm < 0.05 and the CI lies above 0.
- **H-R7b (Mean Teacher):** st-near > st-mt on HEI-MED EX AP. Same rule.
- **H-R7c (Mean Teacher, cardiac):** st-near not worse than st-mt on vendorA Dice by more than delta = 0.01
  (Wilcoxon on d + delta > 0; supported when p_Holm < 0.05 and the CI lower bound is above -delta).

Pre-stated reading:
- H-R7a supported: proximity matters; the chapter may say st-near works because it abstains where the teacher's
  misses are. Not supported: the chapter says ignoring a small share of low-confidence pixels helps, and that where
  they are ignored is not shown to matter.
- H-R7b and H-R7c: st-near is compared with a standard semi-supervised method; each result is reported as it reads.

## 6. Descriptive (not in the Holm family)
- **Ceiling:** gap closed = (arm - teacher) / (st-gt - teacher), per dataset, with a case-bootstrap CI, for st-near,
  st-posonly, st-none and the baselines. Reported only where st-gt - teacher has a CI above 0.
- **Radius:** st-near at 1/128, 1/64 and 1/32 against the teacher and st-none on every target. Pre-stated
  criterion: "robust to the radius" if all three have M - teacher with a CI above 0 on HEI-MED and a CI lower bound
  above -0.01 against st-none on vendorA.
- **Five seeds:** R6's H-R6a to H-R6f and R5's H-R5a and H-R5b recomputed at seeds 0 to 4 on HEI-MED and vendorA,
  with seed-level spread. Descriptive; R6 and R5 verdicts are not re-decided.
- **Fuller metrics (CPU, from histograms already returned and new ones):**
  - pooled AP per dataset from summed histograms, and an IDRiD-style AUPR: precision and recall pooled over all
    test pixels at the challenge's 33 thresholds {0, 1/32, ..., 1} (Porwal et al. 2020, §6.1, read 2026-11-19),
    area by the trapezoid rule over recall. The paper does not state pooling or the area rule, so these two are
    ours and the number is called IDRiD-style, not the challenge score;
  - fair thresholds on an extended grid {0.01, 0.02, 0.03, 0.04} plus R6's {0.05, ..., 0.95}; ties as R6-A1.5;
  - lesion-level F1 and the granularity-controlled F1 at 0.5 (already in every inference table);
  - calibration: expected calibration error over 15 equal-width bins, EX channel, from summed histograms.
- **Pooling across fundus sets:** R6's fixed-effect estimate plus a random-effects estimate (DerSimonian-Laird
  tau², Hartung-Knapp-Sidik-Jonkman CI with k - 1 degrees of freedom).

## 7. Mechanism analysis (descriptive; server-side CPU step on HEI-MED test maps)
Per image and arm, EX channel: mean predicted probability and recall at the arm's fair threshold over
- GT exudate pixels in small (<= 64 px) and in larger components (4-connected, at 1024 px);
- background pixels within 8 px of a GT exudate, and background pixels farther away.
st-near is compared with the teacher, st-none and st-rand. This shows where the AP gain comes from. It does not
test it.

## 8. Integrity
As R6 and A1: package MANIFEST; inputs pinned and checked unchanged; every teacher and student checkpoint
sha256-recorded; students from their own-seed teacher; new teachers trained by the pinned trainer with its default
settings; probabilities in [0, 1]; no `--limit`; pseudo-labels of every new arm recomputed locally from returned
check maps (st-rand included, with its seeding rule); the Mean Teacher loss checked against a numpy reference on
the server before any job; analysis written and tested on synthetic data before the return.

**B3 departure from published UPL (noted here for the chapter):** B3 (PREREG_R6_A1 §A1.4) keeps a pixel when the
flip-std is at or below the pool median. Published UPL-SFDA (Wu et al., IEEE TMI 2023) keeps a pixel when the mean
max-probability over K heads exceeds tau = 0.95 — a confidence criterion, not a disagreement one. The chapter
states this departure. The B3 implementation is unchanged.

## 9. Abort and failure rules
- Server self-test fails (Mean Teacher loss or nnPU): stop before any training.
- A required job fails: the run stops; rerun continues from the last finished job.
- A new seed-3 or seed-4 teacher counts as valid only if it reaches the existing teachers' range minus 0.05:
  - fundus: pooled EX AP on DDR valid >= 0.4823 (R1 teachers 0.5323, 0.5720, 0.5767; `teacher_seed{0,1,2}_ddr_valid.json`
    in the R1 return);
  - M&Ms: checkpoint score (`best_val_score`, mean pooled AP over the 3 structures on source validation) >= 0.9101
    (R5 teachers 0.9601, 0.9608, 0.9617; `mnms/runs/teacher_seed{0,1,2}/done.json` in the R5 return).
  If a new teacher fails, its seed's runs are reported but excluded from the 5-seed analysis, and the hypotheses
  use the remaining seeds.

## 10. Compute
Seeds 0 to 2, new arms: about 20 GPU hours. Seeds 3 and 4: two fundus teachers (about 1.3 h each), two M&Ms
teachers (about 0.4 h each), 11 arms x 2 seeds on HEI-MED (about 0.4 h each) and on vendorA (about 0.13 h each):
about 15 GPU hours. In all about 35 to 40 GPU hours; with four workers on two GPUs, roughly 12 to 20 hours of wall
time, depending on how much two jobs per GPU overlap.

## 11. Changes
The locked file is never edited. Corrections go in amendments.
