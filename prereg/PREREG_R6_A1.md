# PREREG_R6 amendment A1 (DRAFT, NOT LOCKED), 2026-11-18

Amends `PREREG/PREREG_R6.md` (locked 2026-11-18, sha256 ee831f8f...7918). The locked file is not edited. Written
while building the R6-1 package, before any R6-1 output exists. No HEI-MED model output and no new test result has
been read. The R6-0 return holds ground truth only.

## A1.1 st-near was never trained on IDRiD (correction of §4)
§4 says M "exist[s] already on IDRiD and e-ophtha". That is wrong for IDRiD. R5 trained st-near on e-ophtha and M&Ms
vendorA only, and R1 trained st-none, st-size, st-sel and st-oracle on IDRiD, not st-near.
Change: R6-1 adds **st-near students on IDRiD** (3 seeds, from the pinned R1 teachers, f* = 1/128, R = 8 px, on the
R1 teacher pool dumps), scored on IDRiD test. IDRiD test has never been read for st-near. These runs feed the §7
pooled estimate and the per-dataset baseline comparisons. They are not in the Holm family.

## A1.2 B1 nnPU, made operational
- Pseudo-label: st-none's (label q >= 128, no ignore). Positives = label pixels; unlabelled = all other pool pixels.
- Prior pi_c per channel and seed = mean of q / 255 over all pool pixels of that channel (label-free), computed in
  the pseudo-label step and recorded.
- Step loss = R1's loss (BCE + soft Dice) on the labelled half of the batch, plus the nnPU risk on the pool half.
- nnPU risk per channel c, over the pool pixels of the batch, with the logistic loss l(z, +1) = softplus(-z) and
  l(z, -1) = softplus(z):
  - Rp+ = mean of softplus(-z) over positives; Rp- = mean of softplus(z) over positives (0 if no positive);
  - Ru- = mean of softplus(z) over unlabelled pixels;
  - Rn = Ru- - pi_c Rp-;
  - risk_c = pi_c Rp+ + Rn if Rn >= -beta, else -gamma Rn (Kiryo et al.'s rule), beta = 0, gamma = 1.
  The pool loss is the mean of risk_c over the 4 channels. No soft Dice term on the pool half, because Dice needs
  defined negatives.
- Before any job, the server checks the torch implementation against a numpy reference (random case and a case in
  the -gamma branch, tolerance 1e-4). A failure stops the run.

## A1.3 B2 CBST-style: ties on uint8 teacher outputs (correction of §3)
Teacher outputs are uint8 (q = rint(255 p)). §3's strict "p below t_bg" is empty whenever the 20th percentile is
q = 0, which is the usual case. Change: both thresholds use the inverted CDF on the q histogram of the channel
(smallest q with cumulative share >= the fraction), and both sides are inclusive:
- label: q >= t_fg, t_fg = 80th percentile of q over pool pixels with q >= 128;
- background: q <= t_bg, t_bg = 20th percentile of q over pool pixels with q < 128;
- ignore: every other pixel.
Because of ties, the labelled and background shares can exceed 20 %. The achieved shares are recorded and reported.

## A1.4 B3 UPL-style: quantisation and median (made operational)
- Uncertainty u = population standard deviation (ddof 0) of p over 4 flips (none, horizontal, vertical, both), from
  a new flip inference of the same pinned teacher. Stored as uint8 rint(510 u), clipped to 0..255 (u <= 0.5).
- Median per channel and seed = the lower median of that histogram over all pool pixels (inverted CDF at 0.5).
- label: q >= 128 and u <= median; ignore: u > median (strict); background: every other pixel. q is the existing
  pinned teacher dump of the pool (the new R6 teacher dump for HEI-MED).
- If the median is 0, every pixel with any flip disagreement is ignore. This follows the locked rule and is reported.

## A1.5 Fair thresholds (§5, made operational)
- t is chosen per arm **and per seed** (each seed is a different model), on DDR valid images holding EX, EX channel,
  mean per-image Dice, empty-in-both = 1. Ties: closest to 0.5, then the smaller t.
- Dice at any t on the 0.05 grid is computed exactly from the per-image histograms that inference already writes
  (bins floor(1000 p); p >= t <=> bin >= 1000 t). Test-side Dice at t uses the same route. The analysis checks it
  against inference's own Dice at 0.5.
- H-R6f: per-image Dice of M and of the teacher at their own t, HEI-MED test images holding EX, seed mean per image.
- M&Ms (descriptive): per-slice mean over the 3 structures on source-validation slices, then per case on vendorA
  test.
- For descriptive fair-threshold tables, DDR-valid (or M&Ms source-validation) inference is also run for the
  existing comparator runs: R1 st-none (IDRiD), stage 2 st-none and st-posonly (e-ophtha), R5 st-near (e-ophtha),
  and R5's M&Ms teacher, st-none, st-posonly and st-near. These are read-only runs; only new inference is written.

## A1.6 Comparators for §7 (made explicit)
IDRiD teacher and st-none: R1 return. e-ophtha teacher, st-none and st-posonly: stage 2 return. e-ophtha st-near:
R5 return. M&Ms teacher, st-none, st-posonly and st-near: R5 return. Each file is checked against its return's
MANIFEST.

## A1.7 Second backbone (§7, made operational)
- torchvision `deeplabv3_resnet50`, no pretrained weights, 4 output channels, no auxiliary head; its 'out' map is
  the logit. Loss, schedule, crop, batch and DDR-valid checkpointing as R1's teacher (`r1_config.json`).
- Pseudo-labels none and near from the DeepLabV3 teacher's own IDRiD pool dump; students st-none and st-near.
- These jobs run last. If torchvision lacks the model, the server self-test fails, or a job fails (for example out
  of memory), the item is recorded as not run and the rest of R6-1 continues.

## A1.8 What does not change
The Holm family of 6 on HEI-MED test, every endpoint, test and decision rule, M = st-near, the seeds, and §8 and §9.
