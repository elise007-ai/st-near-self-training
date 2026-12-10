# PREREG_R7V2 (DRAFT): independent reproduction of the IDRiD and e-ophtha per-image AP of R1 to R7

Status: draft 2026-11-21, written after R7-V (D-73) and the scoping (D-74), before any R7-V2 data exist. Binding when
copied to `PREREG/PREREG_R7V2.md` with its sha256 in `PREREG/PREREG_R7V2.md.sha256`.

## 1. Purpose
Erratum E-4: every per-image AP on IDRiD test and e-ophtha test was computed on the server by `r1_core.ap_exact` on
raw probabilities and has not been reproduced off the server. R7-V closed this for HEI-MED. R7-V2 returns the exact
inputs of `ap_exact` for the 115 returned IDRiD-test and e-ophtha-test tables (R1, stage 0, stage 1, R4, stage 2, R5,
R6-1, R7; 112 checkpoints; 106 U-Net, 9 DeepLabV3) so that their AP, and the six confirmatory families that rest on
them, can be recomputed here. It tests no new hypothesis and changes no verdict by itself.

## 2. Runs (server)
Each table's run is pinned by its path and by the checkpoint sha256 in the table's returned inference record; the
run's done.json and checkpoint file must both match, and its architecture must match the done.json. All 115 runs
were trained with the pinned `r1_config.json` (sha256 3a1a5940...); every earlier trainer copy has the same
`predict`, `UNet`, `block`, `autocast` and `load_ckpt` as the pinned `r1_torch_s6.py` (checked by source hash), so
inference uses `r1_torch_s6.py`'s `make_net` and `predict` unchanged, mixed precision, 1024 px, on the prep folders
R7 linked from R6-1. Per test image and per channel EX and HE holding that lesion, the server writes the distinct
float32 probability values in descending order with the lesion and other pixel counts at each, merging consecutive
values without lesion pixels (AP unchanged), and `ap_exact` on the same probabilities.

## 3. Checks and decision rule (here, CPU)
- **V0 (transcription, done before lock):** the six families below, computed from the returned per-image tables,
  equal the reported confirmatory tables on all 23 rows (mean difference, p, p_Holm within 1e-9; verdict equal).
  Result: 23/23 (`CODE/r7v2/check_transcription.py`, 2026-11-21).
- **V1 (the tool):** for every run, image and channel, AP computed here from the returned counts equals the server's
  `ap_exact` on the same inference within 1e-12; counts sum to the image's pixels; values strictly descending; the
  lesion pixel count equals the reported table's gt_pixels; the images holding the lesion are the table's.
- **V2 (the reported tables):** for every run, image and channel, |AP_new - AP_table| <= 0.001.
- **V3 (the verdicts):** the six families recomputed with AP_new (seeds 0 to 2, seed mean per image; one-sided
  Wilcoxon signed-rank, zeros dropped; bootstrap 2000, seed 12345; supported = p_Holm < 0.05 and CI lower bound > 0):
  - **R1:** H-R1 (st-sel > st-none) and H-R2 (st-sel > st-size), EX and HE, Holm over 4. Positive control C-R
    (st-none or ft-src > teacher, unadjusted) recomputed; a lesion whose C-R fails is flagged, as reported.
  - **Stage 0:** H-S0a (st-recall_oracle > R1 st-none) and H-S0b (> R1 teacher), EX and HE, Holm over 4.
  - **Stage 1:** H-S1a (st-band > R1 st-none), H-S1b (st-acp > st-band), H-S1c (st-acp > R1 teacher), EX and HE.
    H-S1b and H-S1c on HE are not testable (A2-S1); Holm over the 4 testable rows.
  - **R4:** st-posonly and st-cand each > R1 st-none (H-R4a), > stage 1 st-band (H-R4b), > R1 teacher (H-R4c), EX,
    Holm over 6.
  - **Stage 2:** H-S2a (st-posonly > teacher) and H-S2b (> st-none), e-ophtha EX, Holm over 2.
  - **R5:** H-R5c (R5 st-near > stage 2 teacher), e-ophtha EX, Holm over 3 with H-R5a and H-R5b's p from the R5
    table.
  Each verdict (and each C-R flag) must equal the reported one, and each mean difference must lie within 0.001 of it.
- **Reading.** V1, V2 and V3 all hold: the IDRiD and e-ophtha per-image AP of R1 to R7 count as independently
  reproduced and erratum E-4 is closed. Otherwise the failing items are listed; those tables and the verdicts that
  rest on them stay "the server reports ...; not independently reproduced", and a verdict that changes is reported
  as a reproduction failure, not as a new verdict. V2 is checked on all 115 tables, including the descriptive ones
  (R6-1 and R7 arms, DeepLabV3), so it also covers the descriptive AP of those rounds.

## 4. Abort
Checkpoint pin or architecture mismatch; a missing run folder or done.json (the DRY run lists them); probabilities
outside [0, 1]; the server's internal check (AP from its own compact counts equal to `ap_exact`) failing. If a run
is missing, the run stops; the remaining tables can be rerun without it only by an amendment.

## 5. Changes
The locked file is never edited. Corrections go in amendments.
