# e4_pkg: E4, st-near against plain self-training on ISIC 2017 (thesis PREREG_E4)

**What it does.** It trains 3 teachers on the nevus domain. For each seed it then trains three students on pseudo-labels of the unlabelled melanoma and seborrheic keratosis training images: st-none (the comparator), st-near (the rule under test) and st-posonly (descriptive only). It scores them on the melanoma and seborrheic keratosis test images with the pinned scorer. The rules are in `PREREG/PREREG_E4.md` and its amendment A1, fixed before any file here was built. The trainer, the pseudo-label rules and the scorer are the pinned Chapter 5 files, unchanged.

**What it needs.** The SynFoC ISIC2017 folder, given as `ISIC=/path`. It holds `melanoma`, `seborrheic_keratosis` and `nevus`, each with `train` and `test`, and in each of those an `image` and a `mask` folder. The folder is only read, and the run checks that it is unchanged at the end.

**Gates.** Before any training the prep stops if a mask is missing or holds values other than 0 and 255, if target test or the pool has fewer than 50 images, or if source validation has fewer than 20. The role counts come from the data by the rule of PREREG_E4 section 3 and are recorded in `prep_done.json`. `DRY=1` already prints the counts and checks the count gates.

## Run
Run it in the folder that should hold `e4_out` (for example the one that holds `r1_out`), in env `s2bc`:

    unzip -o e4_pkg.zip -d e4_pkg
    DRY=1 ISIC=/path/to/ISIC2017 bash e4_pkg/run_e4.sh     # checks everything, starts nothing
    ISIC=/path/to/ISIC2017 bash e4_pkg/run_e4.sh           # smoke phase, then the real run; use tmux

`GPUS=0` uses one GPU only (default `GPUS="0 1"`). Each GPU runs one job at a time, so if one is busy, name the free one. A rerun of the same command continues where it stopped. The smoke phase (4 images per role, 20 iterations, seed 0) runs first in a temp folder and must pass.

If anything prints `STOP`, do not work around it; send the console output back.

**If a training job fails** (the console shows `[gpuN] ... FAILED`): run the same command again, once; finished jobs are skipped. If it stops with `partial run ...` or `... exists without done.json; move it aside`, move exactly what the line names aside (for example `mv e4_out/dumps/ckpt/teacher_seed1.pt e4_out/dumps/ckpt/teacher_seed1.pt.failed1`) and run the command again. PREREG_E4 allows one relaunch from iteration 0 per run. If the same job fails twice, stop and send the console output back; the pre-registered contingency (dropping that seed from every arm, `SEEDS="0 2"`) is decided here, not on the server.

## Send back
Every `e4_return_partNN.zip` in the folder where you ran it. Probability maps and checkpoints stay on the server and must not be deleted.

## On arrival
The zips go, unedited, into `RETURNS/e4_<date>/`. They are hashed and read with `python -I` by `analyse_e4.py`, which checks the manifests and the integrity items, recomputes the check pseudo-labels and scores, and only then reads H-E4.

## Tests made here
`CODE/e4_mock_test.py` runs the whole chain except the shell scripts on a synthetic ISIC tree with a mock trainer. Everything it makes is synthetic and never evidence. The shell scripts have no local test; `DRY=1` and the smoke phase are their first check, on the server.
