# PREREG_R7V (DRAFT): independent reproduction of the HEI-MED per-image AP endpoints of R6 and R7

Status: draft 2026-11-21, written after the R7 adjudication (D-70, erratum E-4) and before any R7-V data exist.
Binding when copied to `PREREG/PREREG_R7V.md` with its sha256 in `PREREG/PREREG_R7V.md.sha256`.

## 1. Purpose
The per-image EX AP endpoints of R6 (H-R6a to H-R6e) and R7 (H-R7a, H-R7b) were computed on the server by
`r1_core.ap_exact` on raw probabilities. The return holds only 1001-bin histograms, which cannot reproduce them
(41 to 51 % of exudate pixels have p < 0.001). R7-V returns the exact inputs of `ap_exact` so the endpoints can be
recomputed here. It tests no new hypothesis and changes no verdict by itself.

## 2. Runs (server)
HEI-MED test (85 images, 28 holding EX), EX channel. Eight arms x five seeds, 40 runs: teacher, st-none, st-near,
B1, B2, B3 (seeds 0 to 2 from R1 / R6-1, seeds 3 and 4 from R7), st-rand and st-mt (R7, seeds 0 to 4). Each run is
the exact run whose inference produced the reported table, pinned by path and checkpoint sha256 taken from that
table's returned record; a mismatch with the run's done.json or the checkpoint file stops the run.
Inference uses the pinned trainer's own model builder and `predict()` (`r1_torch_s6.py`, unchanged), mixed
precision as in `r1_config.json`, 1024 px. Per image holding EX the server writes the distinct float32 probability
values in descending order with the counts of exudate and other pixels at each; consecutive values without
exudate pixels are merged into one group (this leaves AP unchanged). It also writes `ap_exact` on the same
probabilities.

## 3. Checks and decision rule (here, CPU)
- **V1 (the tool):** for every run and image, AP computed here from the returned counts equals the server's
  `ap_exact` on the same inference within 1e-12; counts sum to the image's pixel count; the exudate count equals
  the reported table's gt_pixels. A V1 failure means the tool is wrong; nothing is concluded.
- **V2 (the reported tables):** for every run and image, |AP_new - AP_table| <= 0.001 (an allowance for
  non-deterministic GPU kernels between the original and the new inference).
- **V3 (the verdicts):** with AP_new, the pinned paired test (one-sided Wilcoxon signed-rank, zero values dropped;
  image bootstrap of the mean, 2000 resamples, seed 12345) and Holm as originally locked:
  - R6 at seeds 0 to 2, Holm over 6 with H-R6f's p taken unchanged from the R6 table;
  - R7 at seeds 0 to 4, Holm over 3 with H-R7c's p taken unchanged from the R7 table.
  Each verdict must equal the reported one, and each mean difference must lie within 0.001 of the reported one.
- **Reading.** V1, V2 and V3 all hold: the HEI-MED AP endpoints of R6 and R7 count as independently reproduced and
  erratum E-4 is closed for them. Otherwise the failing items are listed; the affected verdicts stay "the server
  reports ...; not independently reproduced", and a verdict that changes is reported as a reproduction failure, not
  as a new verdict.
- Out of scope: the AP endpoints of R1, R4, stage 2 and R5 (IDRiD, e-ophtha); E-4 stands for them.

## 4. Abort
Checkpoint pin mismatch; a run whose architecture is not the U-Net; probabilities outside [0, 1]; the server's
internal check (AP from its own compact counts equal to `ap_exact`) failing.

## 5. Changes
The locked file is never edited. Corrections go in amendments.
