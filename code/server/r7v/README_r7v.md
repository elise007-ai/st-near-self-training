# R7-V server package (Chapter 3), PREREG/PREREG_R7V.md

Re-runs HEI-MED test inference of the 40 runs behind the R6 and R7 AP tables (8 arms x 5 seeds) and returns the
exact inputs of the per-image AP, so the AP endpoints can be reproduced off the server. No training. About 1 to 2 h.

## Run (in /opt/data/private/SynFoC/code_1, next to r1_out, r6_1_out, r7_out; all read only)
    conda activate s2bc
    sha256sum r7v_pkg.zip && unzip r7v_pkg.zip
    DRY=1 bash r7v_pkg/run_r7v.sh
    nohup bash r7v_pkg/run_r7v.sh > r7v_run.log 2>&1 &

- Each run's checkpoint must match its done.json and the pin in r7v_config.json, or the run stops.
- Two jobs per GPU by default; if one runs out of memory, rerun with `PER_GPU=1` in front. Finished runs are skipped.
- At the end r1_out, r6_1_out and r7_out are checked unchanged and the output is packed as r7v_return_partNN.zip.

## Send back
Every `r7v_return_partNN.zip`, and `r7v_run.log`.
