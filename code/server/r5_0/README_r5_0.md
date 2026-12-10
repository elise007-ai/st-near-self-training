# R5 step F-0: st-near gate on existing teacher outputs (Chapter 3)

Step F-0 of `PREREG/PREREG_R5.md` (locked 2026-11-17, sha256
`daa7273c1a52469b256fe3543334bc420d030963b4cdb1b5f3cf56b2255a5de3`). CPU only, no training, a few minutes.

It reads the teacher pool predictions that R1, stage 2 and stage 3 already left on the server. For five distances it
measures how much of the teacher's confident misses st-near would protect, and how much background it would give
up. It then picks the distance on IDRiD exudates only, or stops R5 if none qualifies. The three folders are only
read, and the runner checks afterwards that nothing in them changed.

## Run
In `code_1`, next to `r1_out`, `r2s2_out` and `r2s3_out`:
```bash
DRY=1 bash r5_0_pkg/run_r5_0.sh
```
It must end with `[dry] smoke run OK`. Then:
```bash
bash r5_0_pkg/run_r5_0.sh
```
If any of the three folders sits elsewhere, set `R1_OUT`, `R2S2_OUT` or `R2S3_OUT`.

## Send back
Every `r5_0_return_partNN.zip`, into `uploads`. It is packed whatever the gate says.

## If something stops
- `prep_index.csv missing`: a folder is not where the runner looks. Send `ls` of `code_1`.
- `dump written by checkpoint ...`: the dumps were not made by the pinned teachers. Send the line.
- `No such file` on a dump: the teacher dumps were deleted after the earlier run. Send the line; R5 then needs
  the dumps remade by inference, which is a GPU step.
