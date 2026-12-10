# R2 stage 2, step S2-0: e-ophtha-EX inventory and frozen split (Chapter 3)

Step S2-0 of the draft `PREREG/PREREG_R2S2_DRAFT.md`. CPU only, ground truth only, no model, a few minutes. It fixes
the pool/test split of e-ophtha-EX before any model sees the data, and checks that the test half holds enough
exudate images (abort S2-A0: fewer than 20).

## 1. Before running: the licence
e-ophtha is distributed by ADCIS (https://www.adcis.net/en/third-party/e-ophtha/) after a request form. Read its
terms. Run this step only if they allow use in a thesis and a published paper. If they do not, do not run it.

## 2. Data
Download e-ophtha-EX and put it in its own new folder. Nothing in it is run; the script only reads image files.

## 3. Run
Smoke run first (3 images, temp folder):
```bash
DRY=1 EOPHTHA=/path/to/e_optha_EX bash r2s2_0_pkg/run_r2s2_0.sh
```
It must end with `[dry] smoke run OK`. Then:
```bash
EOPHTHA=/path/to/e_optha_EX bash r2s2_0_pkg/run_r2s2_0.sh
```

## 4. Send back
Every `r2s2_0_return_partNN.zip`, into `uploads`.

## 5. If something stops
- `masks without an image` or `no image found`: the folder layout differs from the one assumed (masks under a folder
  whose name contains "annot", images elsewhere). Send `r2s2_0_out/eophtha_files.csv`.
- `two images share the stem`: send the line.
