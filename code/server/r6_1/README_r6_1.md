# R6 step R6-1: baselines, fair thresholds, HEI-MED, second backbone (Chapter 3)

Step R6-1 of `PREREG/PREREG_R6.md` (locked 2026-11-18, sha256
`ee831f8f9d1fa68a0e99917bb9ac7bdb0a43e21d87c7d584698b491a5a467918`) with amendment `PREREG/PREREG_R6_A1.md`
(locked 2026-11-18, sha256 `a06879f532a4226d2f99a0cec6f5ebc5e89674f60769027a431f2d324dc16b0d`). GPU, about 25 GPU
hours, about 12 to 13 hours of wall time on two GPUs.

It reads, and never writes, `r1_out`, `r2s2_out`, `r5_1_out` and the HEI-MED `DMED` folder, and checks afterwards that
none of them changed. HEI-MED is used for non-commercial research only (Giancardo et al. 2012) and is not
redistributed: the return holds metrics and at most two example maps per pool.

What it does:
1. **Self-test** on the GPU server: the torch nnPU loss against a numpy reference (a failure stops the run), and
   whether torchvision's DeepLabV3-ResNet50 is available (if not, the second backbone is recorded as not run).
2. **Prep:** links R1's and stage 2's preprocessed images; checks every HEI-MED file against the R6-0 manifest and
   preprocesses HEI-MED as R1 did; links R5's M&Ms vendorA images.
3. **Teacher side:** the pinned R1 teachers predict each fundus pool under four flips (uncertainty for B3) and
   HEI-MED; R5's teachers do the same on the M&Ms pool. Pseudo-labels: none, st-near, B2 CBST-style, B3 UPL-style.
4. **Students:** B1 nnPU, B2, B3 on IDRiD, e-ophtha, HEI-MED and M&Ms; st-near and st-none on HEI-MED; st-near on
   IDRiD. Each predicts its test set and DDR valid (or M&Ms source validation) for the fair thresholds.
5. **Comparators:** DDR-valid or source-validation predictions of the existing R1, stage 2 and R5 students.
6. **Second backbone** last: a DeepLabV3 teacher on DDR, then st-none and st-near on IDRiD. A failure here does not
   stop the run.
7. Scores the M&Ms baselines with the pinned `metric_family.py` and packs.

One worker per GPU shares the jobs; a student starts only after its own teacher-side job. A smoke phase (4 images,
20 iterations) runs first into a temp folder.

## Run
In `code_1`, next to `r1_out`, `r2s2_out` and `r5_1_out`:
```bash
DRY=1 HEIMED=/opt/data/private/data/HEI-MED/DMED bash r6_1_pkg/run_r6_1.sh
```
It must end with the plan. Then, inside `tmux`:
```bash
GPUS="0 1" HEIMED=/opt/data/private/data/HEI-MED/DMED bash r6_1_pkg/run_r6_1.sh
```
`GPUS=0` uses one GPU only. A rerun of the same command continues where it stopped.

## Send back
Every `r6_1_return_partNN.zip`, into `uploads`.

## If something stops
- `nnPU torch vs numpy: FAIL`: send the `[selftest]` line; nothing has trained.
- `... does not match its pin` or `... missing or different from the manifest`: an input folder changed. Send the line.
- `GPU n requested, only m visible` or out of memory: check `nvidia-smi`, then rerun with `GPUS=` set to the free one.
- `a GPU worker failed`: read the `[gpuN]` lines above it.
