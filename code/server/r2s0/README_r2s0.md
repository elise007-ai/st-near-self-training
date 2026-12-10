# R2 stage 0: do missed lesions taught as background cause the self-training harm? (Chapter 3)

Runs the experiment pre-registered in `PREREG/PREREG_R2S0.md` (locked 2026-11-15, sha256
`39bdd844f86ce90bbda300201a7ba43c721dbc1420d38a7fe588f274d97c1311`). GPU, about 5 hours.

It reuses the R1 server output `r1_out` READ-ONLY. It needs the preprocessed images, the three R1 teachers, their
IDRiD-pool probability dumps and R1's pseudo-labels. Nothing is written into `r1_out`. The runner checks at the end
that no file there changed.

## 1. Where to run
On the lab server, in `code_1`, next to `r1_out`, in the conda env `s2bc`. Unpack the whole zip so that
`MANIFEST.sha256` sits next to the scripts.

## 2. Run
Check the inputs first. This runs nothing:
```bash
DRY=1 bash r2s0_pkg/run_r2s0.sh
```
Then the real run:
```bash
bash r2s0_pkg/run_r2s0.sh
```
If `r1_out` is elsewhere, set `R1_OUT=/path/to/r1_out`.

Before training, the runner checks the three R1 teacher checkpoints against their pinned sha256 and stops on any
mismatch. Then it runs these steps:
- a smoke phase (4 images, 20 iterations, in a temp folder);
- G0: R1's stored pseudo-labels are recomputed and must match byte for byte;
- the three new pseudo-label sets;
- 10 students: 3 arms × 3 seeds, plus one rerun of R1's unfiltered student for seed 0 to measure run-to-run noise;
- inference of every student on IDRiD test and DDR test;
- packing.

Reruns skip finished steps. A half-finished step stops the run; move that folder aside and rerun.

## 3. Send back
Every `r2s0_return_partNN.zip`, into `uploads`. Checkpoints and pseudo-label dumps stay on the server.

## 4. If something stops
- `teacher seed N ... does not match its pin`: `r1_out` is not the R1 run that was adjudicated. Do not edit the pin.
  Send the line.
- `G0 seed N`: R1's stored pseudo-labels differ from the recomputation. Send the console lines.
- `files in r1_out changed`: something wrote into R1's folder. Send the listed paths.
- smoke phase failure: send the console lines above the STOP. The real output was not touched.
