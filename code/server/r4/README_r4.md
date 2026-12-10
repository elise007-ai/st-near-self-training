# R4: abstaining on the target background (Chapter 3)

Runs `PREREG/PREREG_R4.md` (locked 2026-11-16, sha256
`e33a2f7695c2ddaf235c759e6ac3a68f09bb10b586186b9c02256e5540a79656`): step R4-0 (CPU gate) and step R4-1 (students),
in one run. About 2.5 GPU hours if both arms run.

It reuses the R1 server output `r1_out` READ-ONLY: the preprocessed images and labels, the three R1 teachers, their
probability dumps and R1's pseudo-labels. Nothing is written into `r1_out`, and the runner checks at the end that no
file there changed.

## 1. Where to run
On the lab server, in `code_1`, next to `r1_out`, in the conda env `s2bc`. Unpack the whole zip so that
`MANIFEST.sha256` sits next to the scripts.

## 2. Run
Check the inputs first. This runs nothing:
```bash
DRY=1 bash r4_pkg/run_r4.sh
```
Then the real run:
```bash
bash r4_pkg/run_r4.sh
```
If `r1_out` is elsewhere, set `R1_OUT=/path/to/r1_out`.

The runner checks the three R1 teacher checkpoints against their pinned sha256 before anything else. Then:
- a smoke phase (4 images per split, seed 0, both arms, 20 iterations, in a temp folder);
- R4-0 on the CPU: R1's stored pseudo-labels are recomputed and must match byte for byte; the candidate detector's
  two thresholds are fitted on DDR valid; the masks and both arms' pseudo-labels are built for the 54 pool images;
  the coverage and cost counts, the component table and the gate are written to `gates_r4.json`;
- R4-1 on the GPU: 3 students for st-posonly, and 3 for st-cand only if the gate passed; each is inferred on IDRiD
  test and DDR test;
- packing.

Reruns skip finished steps. A half-finished step stops the run; move that folder aside and rerun.

## 3. Send back
Every `r4_return_partNN.zip`, into `uploads`. Checkpoints and pseudo-label dumps stay on the server. The return
includes the residual histograms, thresholds, counts, component table, gate, per-image metrics and a check folder
(2 pool images with image, label, masks, teacher dumps and pseudo-labels), which the local adjudication uses to
recompute everything byte for byte.

## 4. If something stops
- `teacher seed N ... does not match its pin`: `r1_out` is not the adjudicated R1 run. Do not edit the pin. Send the line.
- `G0 seed N`: R1's stored pseudo-labels differ from the recomputation. Send the console lines.
- `image size ... not divisible by 4`: the preprocessed images are not R1's 1024 px images. Send the line.
- `files in r1_out changed`: something wrote into R1's folder. Send the listed paths.
- smoke phase failure: send the console lines above the STOP. The real output was not touched.
