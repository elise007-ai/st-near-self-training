# R7-V2 server package (Chapter 3), PREREG/PREREG_R7V2.md

Re-runs the IDRiD-test and e-ophtha-test inference of the 115 runs behind the returned AP tables of R1 to R7 and
returns the exact inputs of the per-image AP (EX and HE), so those AP endpoints can be reproduced off the server.
No training. Inference only; probably under an hour on two GPUs.

## Run (in /opt/data/private/SynFoC/code_1, next to r1_out, r2s0_out, r2s1_out, r2s2_out, r4_out, r5_1_out,
## r6_1_out and r7_out; all read only)
    conda activate s2bc
    sha256sum r7v2_pkg.zip && unzip r7v2_pkg.zip
    DRY=1 bash r7v2_pkg/run_r7v2.sh
    nohup bash r7v2_pkg/run_r7v2.sh > r7v2_run.log 2>&1 &

- The DRY run checks the package, the pins, the imports, and that every one of the 115 run folders still has its
  done.json; missing ones are listed and the run stops.
- Each run's checkpoint must match its done.json and the pin in r7v2_config.json, and its architecture must match.
- Two jobs per GPU by default; if one runs out of memory, rerun with `PER_GPU=1` in front. Finished runs are skipped.
- At the end the input folders are checked unchanged and the output is packed as r7v2_return_partNN.zip.

## Send back
Every `r7v2_return_partNN.zip`, and `r7v2_run.log`.
