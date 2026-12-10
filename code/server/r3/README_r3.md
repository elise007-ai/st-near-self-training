# R3 step R3-0: does a signal outside the teacher's confidence recover the missed lesions? (Chapter 3)

Runs step R3-0 of `PREREG/PREREG_R3.md` (locked 2026-11-15, sha256
`3f96d6ff9c90aa1eee5cb0f8ea0e4bd1f5286afd9944158094715d609128cbad`). Inference only, about 1 GPU hour. No student
is trained and no IDRiD test image is read.

It reuses the R1 server output `r1_out` READ-ONLY: the preprocessed images, the three R1 teachers and their stored
probability dumps. Nothing is written into `r1_out`, and the runner checks at the end that no file there changed.

## 1. Where to run
On the lab server, in `code_1`, next to `r1_out`, in the conda env `s2bc`. Unpack the whole zip so that
`MANIFEST.sha256` sits next to the scripts.

## 2. Run
Check the inputs first. This runs nothing:
```bash
DRY=1 bash r3_pkg/run_r3.sh
```
Then the real run:
```bash
bash r3_pkg/run_r3.sh
```
If `r1_out` is elsewhere, set `R1_OUT=/path/to/r1_out`.

Before anything else, the runner checks the three R1 teacher checkpoints against their pinned sha256. Then:
- a smoke phase (4 images per split, seed 0, in a temp folder);
- per seed: AdaBN (BatchNorm statistics re-estimated on the 54 unlabelled IDRiD training images, weights unchanged),
  test-time augmentation (8 flips and rotations), and both together, on the IDRiD pool and DDR valid;
- the ensemble of the three R1 teachers;
- the counts, pooled AP and the gate in `gates_r3.json`;
- packing.

The signal step stops if any of these checks fails:
- the AdaBN weights differ from the teacher's;
- a second AdaBN estimation does not reproduce the statistics;
- the identity view of the augmentation differs from the plain teacher;
- the plain teacher does not reproduce R1's stored predictions.

Reruns skip finished steps. A half-finished step stops the run; move that folder aside and rerun.

## 3. Send back
Every `r3_return_partNN.zip`, into `uploads`. The signal maps and the AdaBN states stay on the server; R3-1 needs
them if the gate passes. The return includes the counts, AP tables, the gate and a small check folder (2 pool
images), which the local adjudication uses to recompute the counts.

## 4. If something stops
- `teacher seed N ... does not match its pin`: `r1_out` is not the adjudicated R1 run. Do not edit the pin. Send the line.
- `adabn checks failed`: send `r3_out/signal_seedN_FAILED.json` and the console lines.
- `plain teacher differs from R1 stored dumps`: send the console line. This means the inference differs from R1's.
- `files in r1_out changed`: something wrote into R1's folder. Send the listed paths.
- smoke phase failure: send the console lines above the STOP. The real output was not touched.
