# R2 stage 2, step S2-1: confirm st-posonly on e-ophtha exudates (Chapter 3)

Runs `PREREG/PREREG_R2S2.md` (locked 2026-11-16, sha256
`ed32e67e3f54eb6f0a97833c5acebf63b15dbf65928772bf141c8462c175164e`). GPU, about 3 hours.

e-ophtha is used under the ADCIS licence (non-commercial research; do not share the data). Any publication cites
Decencière E, et al., TeleOphta, IRBM (2013), doi 10.1016/j.irbm.2013.01.010, with the TeleOphta Consortium
acknowledgment.

It reuses the R1 server output `r1_out` READ-ONLY (the three R1 teachers, R1's preprocessed DDR train and test).
Nothing is written into `r1_out` or into the e-ophtha folder; the runner checks `r1_out` at the end.

## 1. Data
Copy the e-ophtha-EX folder that holds `EX/`, `healthy/` and `Annotation_EX/` to the server, in its own folder (from
the Kaggle archive: `e_ophtha_EX/e_optha_EX/`). The runner checks all 129 image and mask files against the pinned
`eophtha_data_manifest.csv` and stops if any is missing or different. The pool/test split is the frozen
`eophtha_split.csv` from S2-0 (pool 42 with 23 EX, test 40 with 24 EX).

## 2. Where to run
On the lab server, in `code_1`, next to `r1_out`, in the conda env `s2bc`. Unpack the whole zip.

## 3. Run
```bash
DRY=1 EOPHTHA=/path/to/e_optha_EX bash r2s2_pkg/run_r2s2.sh
```
Then:
```bash
EOPHTHA=/path/to/e_optha_EX bash r2s2_pkg/run_r2s2.sh
```
Steps: smoke phase (4 images, 20 iterations, temp folder) -> prep -> per seed, the teacher predicts the e-ophtha pool
(unlabelled) and test -> pseudo-labels (none, posonly) -> students st-none and st-posonly per seed -> inference on
e-ophtha test and DDR test -> pack. Reruns skip finished steps; a partial step stops the run.

## 4. Send back
Every `r2s2_return_partNN.zip`, into `uploads`.

## 5. If something stops
- `e-ophtha files missing or different from the manifest`: EOPHTHA does not point at the same data. Send the line.
- `teacher seed N ... does not match its pin`: `r1_out` is not the adjudicated R1 run. Send the line.
- smoke phase failure: send the console lines above the STOP.
