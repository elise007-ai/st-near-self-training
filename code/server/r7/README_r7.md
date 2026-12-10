# R7 server package (Chapter 3), PREREG/PREREG_R7.md, locked 2026-11-19, sha256 21f66112...d7d0

Runs in `/opt/data/private/SynFoC/code_1`, next to `r1_out`, `r2s2_out`, `r5_1_out` and `r6_1_out` (all read only).

## Run
    cd /opt/data/private/SynFoC/code_1
    conda activate s2bc
    unzip r7_pkg.zip
    DRY=1 bash r7_pkg/run_r7.sh          # checks inputs and pins, prints the plan; trains nothing
    nohup bash r7_pkg/run_r7.sh > r7_run.log 2>&1 &

- Two jobs per GPU by default (`PER_GPU=2`, GPUs 0 and 1). If a job runs out of memory the run stops; rerun with
  `PER_GPU=1`. Reruns skip finished jobs and never overwrite.
- Order: self-test (Mean Teacher torch against numpy; stops on failure), prep (links r6_1_out read only), identity run
  (pinned trainer against the R7 copy), smoke phase (4 images, 20 iterations, seeds 0 and 3), then all jobs.
- Seeds 0 to 2: st-rand, st-gt, st-mt, st-near 1/64 and 1/32 on IDRiD, e-ophtha, HEI-MED and M&Ms vendorA.
  Seeds 3 and 4: new fundus and M&Ms teachers (validity recorded, never stops the run), then 11 arms on HEI-MED and
  vendorA.
- At the end the input folders are checked unchanged and the return is packed as `r7_return_partNN.zip` (under
  18 MB each; probability maps and checkpoints stay on the server).

## Send back
Every `r7_return_partNN.zip`, and `r7_run.log`.
