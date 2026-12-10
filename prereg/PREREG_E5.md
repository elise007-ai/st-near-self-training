# PREREG_E5: does the st-near ranking advantage survive full-precision inference? (DECISIONS T-17, T-18; programme E5)

Status: written 2026-11-30, before any E5 file was built or run and before any full-precision probability exists.
Binding once its sha256 is in `PREREG/PREREG_E5.md.sha256` and committed. Inference only, no training. Approved by the
user ("Yes, plan it", 2026-11-30, after the deck raised it). Thesis-only (T-17 point 4).

## 1. Question and why the thesis needs it

Chapter 5's supported gain is a per-image ranking gain, and Section 5.10.2 places it among pixels with probability at
or above 0.999. Every forward pass of that chapter ran under mixed precision, so the probability is the
single-precision logistic function of a half-precision output. Ledger C3-118 measures what that allows: 892 attainable
probabilities in [0.999, 1] against 16 778 in single precision, with the returned tables using 53 % to 89 % of the 892
and nothing between them. Pixels whose outputs round together are tied, and the ranking inside that interval is the
ranking of half-precision outputs.

The gap this closes is named in Section 5.12.1 and is the first question of the committee review
(`DOCS/REVIEW_committee_2026-11-28.md`, section E): the thesis cannot say how much of the advantage would survive a
full-precision forward pass, because no such run exists. Section 5.10.2's bound is one-sided: tying the whole interval
above 0.999 removes the advantage, which is the worst case, not the counterfactual.

**What E5 does not change.** The weights are not retrained. Mixed-precision training keeps single-precision
parameters and casts only the activations, so the pinned checkpoints already hold single-precision weights. E5 runs
the same model on the same images with the same scorer, changing one thing: the precision of the forward pass. It is
the counterfactual the thesis is missing, not a new model.

## 2. Known at lock (disclosure)

- The fp16 results E5 re-reads, in full: the five R6 comparisons on HEI-MED (ledger C3-087; st-near minus the teacher
  +0.032, plain self-training +0.012, nnPU +0.046, CBST-style +0.016, UPL-style +0.009, every interval above 0) and
  the two R7 AP comparisons (C3-098; random-ignore +0.013, Mean Teacher +0.030 at p_Holm 0.0496).
- The precision measurements of C3-118, including the 892 and 16 778 counts and the per-arm occupancy.
- The seed-aware reading of C3-119: inside each seed, the teacher comparison meets the locked rule in 5 of 5 seeds,
  plain self-training, nnPU and CBST-style in 4 of 5, the random-ignore control in 3 of 5, and Mean Teacher and
  UPL-style in 1 of 5.
- That tying everything at or above 0.999 removes the advantage on every comparator (Section 5.10.2, C3-110, C3-116).
- **Not known at lock:** any full-precision probability, score, difference or verdict. No E5 inference has been run,
  and no fp32 probability of any arm on any image exists anywhere in this project.

## 3. Runs and data (rule fixed here)

- The 40 pinned runs of R7-V: 8 arms (teacher, st-none, st-near, st-rand, st-mt, st-b1, st-b2, st-b3) x 5 seeds
  (0 to 4), each identified by the checkpoint sha256 in `r7v_config.json`. The package stops on any run whose
  `done.json` checkpoint hash or whose checkpoint file does not match its pin.
- Images: the HEI-MED test split as R7-V read it, from the same prepared folder (`r7_out/fundus`), 85 images of which
  28 hold exudates. The package stops if either count differs.
- Channel and endpoint: the exudate channel, per-image exact average precision, by the pinned
  `r1_core.ap_exact`, on the 28 images holding exudates. Seed mean per image, as the locked R6 and R7 rules use.
- Precision: `predict()` of the pinned trainer with its `amp` argument false, so the forward pass runs in single
  precision. Nothing else in the configuration changes.
- The package writes, per image, the distinct probability values with the exudate and other pixel counts at each, as
  R7-V does, so every score can be recomputed off the server.

## 4. Gates, checked before the runs are read (STOP if one fails)

1. Every one of the 40 checkpoints matches its pin, and the trainer, core and config files match the R7-V pins.
2. **The weights are single precision.** Every parameter of each loaded model must be float32, and the package records
   the dtype of each. This is the one assumption of section 1 that could not be checked on this machine, which has
   neither torch nor any checkpoint: the pinned trainer builds the network without any `.half()` call and uses
   autocast, which casts activations and not parameters, so the saved weights should be float32. The gate verifies it
   on the server rather than trusting that reading. If any parameter is half precision, E5 stops without being read,
   because the counterfactual would then not be the one section 1 describes.
3. Each run's own `ap_exact` on its compact counts agrees to 1e-12, as in R7-V.
4. **The precision actually changed.** The released R7-V value tables hold the fp16 probabilities of these same 40
   runs, so the check is paired and needs no new threshold: for each run, the number of distinct values at or above
   0.999 under full precision must exceed the same count under mixed precision. This must hold in at least 36 of the
   40 runs, and in at least one run the fp32 count must exceed 892, which is the ceiling a half-precision output
   allows (C3-118). If either fails, the forward pass did not run in the precision E5 claims, and nothing is read as
   evidence.

## 5. Endpoint, tests and decision rules

The locked R6 and R7 rules are reused unchanged on the fp32 scores: one-sided Wilcoxon signed-rank test on the paired
per-image differences with zeros dropped, the image bootstrap of the mean (2 000 resamples, seed 12345), and Holm
inside each round's family (over 5 for R6, over 3 for R7, as those rounds locked them). A comparison **holds** when
its Holm-adjusted p is below 0.05 and its interval lies above 0, which is the R6 and R7 condition.

- **H-E5.1 (confirmatory).** Under full-precision inference, the five R6 comparisons on HEI-MED all hold.
  Supported when 5 of 5 hold; not supported otherwise, and the count is reported either way.
- **H-E5.2 (confirmatory).** Under full-precision inference, the two R7 AP comparisons hold.
  Supported when 2 of 2 hold; not supported otherwise, with the count reported.

No further correction is applied across the two hypotheses. Each is a count over a family that already carries its own
round's Holm correction, and a count has no p-value to correct; adding a second correction would have no defined
meaning. The two counts are reported side by side.

**Pre-stated reading, fixed now for every outcome.**

| Outcome | What Chapter 5 will say |
|---|---|
| Both supported | The ranking advantage does not depend on the inference precision: it holds when the forward pass can express 16 778 values in the top interval as it did when it could express 892. The strongest objection to the chapter's main result is answered, and the precision paragraph of Section 5.10.2 reports it. |
| H-E5.1 supported, H-E5.2 not | The advantage over the teacher and the single-round baselines survives; the advantage over the random-ignore control or Mean Teacher does not. Chapter 5 narrows the claim to the comparators that survive, and names those that do not. These are the two comparisons C3-119 already finds resting on one seed in five. |
| Neither supported, or H-E5.2 only | The advantage as reported depends on the inference precision. Chapter 5 says so in Section 5.10, the contribution in Chapter 1 and the conclusion in Chapter 7 are narrowed to what survives, and the fp16 result is reported beside the fp32 one as a measurement of the dependence. |

A verdict that moves either way is written into the chapter. No outcome is set aside.

**Descriptive, no correction:** the per-image difference between the fp32 and fp16 scores, per arm; the number of
distinct values and of tie groups at or above 0.999 under each precision; the same two hypotheses read inside each
seed separately, as C3-119 reads them; whether the mask at probability 0.5 changes at all, which bears on whether any
threshold-based result could move.

## 6. Validity

- A test mode runs first on four images with a synthetic model, prints SYNTHETIC, and its outputs are never evidence.
- No training, so no seed can fail and be dropped. A run whose inference fails is retried once; if it fails again, the
  run is reported as missing and both hypotheses are read on the arms that returned, with the same rule and the
  shortfall stated.
- Integrity as R7-V and T-18: package MANIFEST, every pin checked before anything runs, the data folder read and never
  written, probabilities checked finite and inside [0, 1], every score recomputed off the server from the returned
  value tables before it is used.
- The fp16 scores E5 is compared against are not recomputed here: they are the released R7-V values already pinned in
  the ledger (C3-087, C3-098, C3-118).

## 7. Compute

Inference only on 40 runs x 85 images at 1 024 px, with no training and no backward pass: well under one GPU hour, and
about 20 to 40 minutes of wall time on one GPU. This is why the experiment is worth running at all.

## 8. Reporting and timing

Every result is reported, supported or not. Ledger rows carry the prefix E5- before any number enters Chapter 5,
Chapter 1 or Chapter 7. The locked file is never edited; corrections go in amendments, as PREREG_E4 did with its A1.
Under T-17 point 5 this must be adjudicated by about 2026-12-10, which an inference-only run of under an hour meets
with the deadline of 2026-12-25 well clear.
