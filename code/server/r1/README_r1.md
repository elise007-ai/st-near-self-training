# R1: retinal transfer test with component-filtered pseudo-labels (Chapter 3)

Runs the experiment pre-registered in `PREREG/PREREG_R1.md` (locked 2026-11-14, sha256
`c89a1adb6da78ebcde144b66c06bf4bab01104c92205ea85d0855949f706018e`). GPU. Train on DDR, adapt to IDRiD with
pseudo-labels filtered by component, test on IDRiD. The run order is fixed so that no IDRiD prediction is made until
the DDR-only gates (A1 and the go/no-go G) have decided whether to continue.

## 1. Where to run
The lab server, in `code_1` (conda env `s2bc`, with torch and a GPU). This package is self-contained: it does not
import the SynFoC or S²BC code. Unpack the whole zip so `MANIFEST.sha256` sits next to the scripts.

## 2. Data (same folders as R0, nothing in them is run)
- DDR `lesion_segmentation` (757 images, split 383/149/225).
- IDRiD `A. Segmentation` (81 images, official 54/27).
Each dataset in its own folder. The script finds images and masks exactly as R0 did (the pinned
`retina_inventory.py`), so the counts must match R0; a different count stops the run.

## 3. Run
Smoke first (same command, writes into a temp folder, 4 images per split):
```bash
DRY=1 DDR=/path/to/DDR/lesion_segmentation IDRID="/path/to/A. Segmentation" bash r1_pkg/run_r1.sh
```
`DRY=1` only checks the inputs and prints the plan. The real run:
```bash
DDR=/path/to/DDR/lesion_segmentation IDRID="/path/to/A. Segmentation" bash r1_pkg/run_r1.sh
```
It first runs an internal smoke phase (tiny, into a temp folder); if that fails the run stops before touching the real
output. Then, per seed (0, 1, 2): train a teacher on DDR train, pick the checkpoint by mean DDR-valid pooled AP over
EX and HE, and infer DDR valid. Then it fits the operators on DDR valid and writes `gates.json`.
- If `decision` is `stop_A1` (teacher too weak) or `stop_G` (no headroom for filtering even with a perfect filter),
  the run stops here and packs what exists. No IDRiD image is ever predicted. This is a valid, pre-registered outcome.
- If `decision` is `go`, it predicts DDR test and IDRiD (train unlabelled, test), builds pseudo-labels (none, size,
  sel, oracle), trains the five students per seed, infers them on IDRiD test and DDR test, and scores.

Reruns skip finished steps. A half-finished step stops the run with a message; move that folder aside (never delete a
result you still need) and rerun. Expect roughly a day on one modern GPU for the full `go` path; `OUT=`, `SEEDS=` and
`WORKERS=` can be set in the environment.

## 4. Send back
Every `r1_return_partNN.zip` (put them in `uploads`). Dumps (`r1_out/dumps/`, the probability maps and checkpoints)
are left out of the zip by design; the per-image metrics, histograms, component tables, `gates.json` and `ops.json`
are included, which is everything the local adjudication needs.

## 5. If something stops
- `STOP: ... images, expected N`: the folder layout or split differs from R0. Send `r1_out/prep_index.csv`.
- `STOP: CUDA is not available`: run on a GPU node inside env `s2bc`.
- `STOP: package files changed (MANIFEST.sha256)`: the zip was edited or not fully unpacked; unpack it again.
- smoke phase failure: send the console lines above the STOP; nothing in the real output folder was touched.

## 6. What is checked on return (local, CPU)
`CODE/r1/analyse_r1.py` verifies the MANIFEST, that every probability is in [0, 1], that each inference used its run's
checkpoint and each student started from its own-seed teacher, and refits the operators from the returned DDR-valid
tables (size A and keep threshold equal, selector coefficients within 1e-6). Only then, and only if `decision` is
`go`, does it read the hypotheses.
