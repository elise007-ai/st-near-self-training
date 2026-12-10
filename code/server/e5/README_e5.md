# E5 server package, PREREG/PREREG_E5.md

Re-runs the HEI-MED test inference of the same 40 runs as R7-V (8 arms x 5 seeds), with **mixed precision off**, and
returns the exact inputs of the per-image average precision. No training, no new model, no new data: the only
difference from R7-V is the precision of the forward pass. Well under one GPU hour.

Why: Chapter 5's ranking gain lives among pixels at or above probability 0.999, where a half-precision output allows
only 892 distinct values. The thesis cannot say how much of the gain survives full precision, because no such run
exists. This is that run.

## Run (in /opt/data/private/SynFoC/code_1, next to r1_out, r6_1_out, r7_out; all read only)
    conda activate s2bc
    sha256sum e5_pkg.zip && unzip e5_pkg.zip
    DRY=1 bash e5_pkg/run_e5.sh
    nohup bash e5_pkg/run_e5.sh > e5_run.log 2>&1 &

- Each run's checkpoint must match its `done.json` and the pin in `e5_config.json`, or the run stops.
- Every model parameter and every floating-point buffer is checked to be float32 before inference; the run stops if
  any is not. This is gate 2 of the pre-registration, as corrected by `PREREG_E5_A1.md`: the first package also
  counted BatchNorm's integer step counters (`num_batches_tracked`, 18 per model) and stopped every run on them
  before reading any image. Those counters are now recorded, not failed.
- **Rerun after the 2026-11-30 stop:** unzip this package over the old `e5_pkg` (or move the old one aside first).
  The old `e5_out` holds no result (`fine/` is empty), so it can stay; the run makes a fresh claims folder.
- Two jobs per GPU by default; if one runs out of memory, rerun with `PER_GPU=1` in front. Finished runs are skipped.
- At the end `r1_out`, `r6_1_out` and `r7_out` are checked unchanged and the output is packed as
  `e5_return_partNN.zip`.

## Send back
Every `e5_return_partNN.zip`, and `e5_run.log`.

## What happens here afterwards
The returned value tables are hashed, every score is recomputed off the server, the four gates of PREREG_E5 section 4
are checked, and the locked R6 and R7 rules are reapplied to the float32 scores. The outcome is written into Chapter 5
whichever way it falls; the readings are fixed in advance in section 5 of the pre-registration.
