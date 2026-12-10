# R2 stage 1: finding the missed lesions without labels (Chapter 3)

Runs the experiment pre-registered in `PREREG/PREREG_R2S1.md` (locked 2026-11-15, sha256
`fc47f9f8953127cad8c53862dbf98bea9545cba7b9f4b890d995b6865efad275`). GPU, about 4 hours.

It reuses the R1 server output `r1_out` READ-ONLY, as stage 0 did: the preprocessed images, the three R1 teachers, their
DDR-valid and IDRiD-pool probability dumps and R1's 'none' pseudo-labels. Nothing is written into `r1_out`, and the
runner checks at the end that no file there changed. Stage 0's output `r2s0_out` is not needed.

## 1. Where to run
On the lab server, in `code_1`, next to `r1_out`, in the conda env `s2bc`. Unpack the whole zip so that
`MANIFEST.sha256` sits next to the scripts.

## 2. Run
Check the inputs first. This runs nothing:
```bash
DRY=1 bash r2s1_pkg/run_r2s1.sh
```
Then the real run:
```bash
bash r2s1_pkg/run_r2s1.sh
```
If `r1_out` is elsewhere, set `R1_OUT=/path/to/r1_out`.

The runner checks the three R1 teacher checkpoints against their pinned sha256 before anything else. Then:
- a smoke phase (4 images per split, 20 iterations, in a temp folder);
- G0: R1's stored 'none' pseudo-labels are recomputed and must match byte for byte;
- the promotion selector and its threshold, fitted on DDR valid only;
- three pseudo-label sets on the IDRiD pool: band, acp, band25;
- 9 students (3 arms × 3 seeds), each inferred on IDRiD test and DDR test;
- packing.

Reruns skip finished steps. A half-finished step stops the run; move that folder aside and rerun.

## 3. Send back
Every `r2s1_return_partNN.zip`, into `uploads`. Checkpoints and pseudo-label dumps stay on the server. The return
includes the candidate tables, the fitted selector and a small check folder (5 pool images per seed), which the local
adjudication uses to recompute the pseudo-labels.

## 4. If something stops
- `teacher seed N ... does not match its pin`: `r1_out` is not the adjudicated R1 run. Do not edit the pin. Send the line.
- `G0 seed N`: R1's stored pseudo-labels differ from the recomputation. Send the console lines.
- `files in r1_out changed`: something wrote into R1's folder. Send the listed paths.
- smoke phase failure: send the console lines above the STOP. The real output was not touched.
