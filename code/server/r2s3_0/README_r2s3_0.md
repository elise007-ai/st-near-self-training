# R2 stage 3, step S3-0: M&Ms inventory and frozen roles (Chapter 3)

Step S3-0 of `PREREG/PREREG_R2S3.md` (locked 2026-11-16, sha256
`16310e6ac14dec1cf09d73eed3609eaf7cb8940a9d127bf1dcedc1569f669ee4`). CPU only, ground truth only, no model, a few
minutes. It reads the M&Ms data the SynFoC code already uses (`vendorA`..`vendorD`, each `train`/`test` with `image/`
and `mask/` PNGs) and nothing in it is changed.

It reports image and mask counts, checks the masks, finds the case (patient) of every slice, checks that no vendorB
case is in both train and test, picks the source validation cases, writes a sha256 manifest of every file, and
checks that vendorB test holds at least 20 cases.

## Run
Smoke run first (3 images per folder, temp folder):
```bash
DRY=1 MNMS=/opt/data/private/data/mnms bash r2s3_0_pkg/run_r2s3_0.sh
```
It must end with `[dry] smoke run OK`. Then:
```bash
MNMS=/opt/data/private/data/mnms bash r2s3_0_pkg/run_r2s3_0.sh
```
If the data sits elsewhere, point `MNMS` at the folder that holds `vendorA` to `vendorD`.

## Send back
Every `r2s3_0_return_partNN.zip`, into `uploads`. It is packed even if a gate fails.

## If something stops
- `missing image folders`: `MNMS` points at the wrong folder. Send `ls $MNMS`.
- `no mask for ...`: an image has no mask at the expected path. Send the line.
