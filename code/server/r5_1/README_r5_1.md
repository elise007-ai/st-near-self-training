# R5 step F-1: st-near on M&Ms (vendorA target) and on e-ophtha exudates (Chapter 3)

Step F-1 of `PREREG/PREREG_R5.md` (locked 2026-11-17, sha256
`daa7273c1a52469b256fe3543334bc420d030963b4cdb1b5f3cf56b2255a5de3`). Gate G-R5 passed with f* = 1/128, so st-near
ignores low-confidence pixels within 8 px of the teacher's foreground on fundus and 2.25 px on M&Ms. GPU, about 3.6
GPU hours, about 2 hours of wall time on two GPUs.

What it does:
1. **M&Ms**, vendorA as the target and vendors B, C, D as sources: checks every file against the S3-0 manifest, trains
   3 new teachers, builds pseudo-labels none, posonly and near on the vendorA pool, and trains the three students per
   seed. Roles: source train 162 cases, source validation 18, source test 45, pool 76, test 19.
2. **e-ophtha**: trains st-near students from the pinned R1 teachers on stage 2's e-ophtha pool predictions, and
   predicts e-ophtha test and DDR test.
3. Scores M&Ms with the pinned P1 `metric_family.py`, checks that the M&Ms, `r1_out` and `r2s2_out` folders did not
   change, and packs.

One worker runs on each GPU and they share the jobs; an M&Ms student starts only after its own teacher. A smoke
phase (4 images per role, 20 iterations) runs first into a temp folder.

## Run
In `code_1`, next to `r1_out` and `r2s2_out`:
```bash
DRY=1 MNMS=/opt/data/private/data/mnms bash r5_1_pkg/run_r5_1.sh
```
It must end with the plan. Then, inside `tmux`:
```bash
GPUS="0 1" MNMS=/opt/data/private/data/mnms bash r5_1_pkg/run_r5_1.sh
```
`GPUS=0` uses one GPU only. A rerun of the same command continues where it stopped.

## Send back
Every `r5_1_return_partNN.zip`, into `uploads`.

## If something stops
- `files missing or different from the manifest`: the M&Ms copy is not the one S3-0 read. Send the line.
- `... does not match the pin` for R1 or stage 2: those folders changed since their runs. Send the line.
- `GPU n requested, only m visible` or out of memory: check `nvidia-smi`, then rerun with `GPUS=` set to the free one.
- `a GPU worker failed`: read the `[gpuN]` lines above it.
