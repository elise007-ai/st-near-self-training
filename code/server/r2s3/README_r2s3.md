# R2 stage 3, step S3-1: no-harm test of st-posonly on M&Ms (Chapter 3)

Step S3-1 of `PREREG/PREREG_R2S3.md` (locked 2026-11-16, sha256
`16310e6ac14dec1cf09d73eed3609eaf7cb8940a9d127bf1dcedc1569f669ee4`) with amendment `PREREG/PREREG_R2S3_A1.md`
(locked 2026-11-17, sha256 `41257ecbb8726c023d48752adc274832a2e72c3c5e39272e58b3c36f35212280`; case = 3-digit
subject ID). GPU, about 6 to 7 hours. It reads only the M&Ms folder, which it never writes. No R1 output is needed.

What it does:
1. Checks every M&Ms file against the S3-0 manifest and uses the roles frozen by S3-0 and A1: source train 140 cases,
   source validation 16, source test 39 (vendors A, C, D), pool 100 and test 25 (vendorB).
2. Trains 3 teachers on the source train cases (R1 U-Net and schedule, 288 px, crop 256), each checkpointed by the
   mean pooled AP of the three structures on the source validation cases.
3. Builds pseudo-labels on the vendorB pool and trains students st-none and st-posonly per seed, as R4 and stage 2.
4. Predicts vendorB test and the source test, scores them with the pinned P1 `metric_family.py`, and packs.

A smoke phase (4 slices per role, 20 iterations) runs first into a temp folder.

## Run
```bash
DRY=1 MNMS=/opt/data/private/data/mnms bash r2s3_pkg/run_r2s3.sh
```
It must end with the plan. Then, inside `tmux` or `screen` because it takes hours:
```bash
GPUS="0 1" MNMS=/opt/data/private/data/mnms bash r2s3_pkg/run_r2s3.sh
```
One worker runs on each GPU and they share the 9 jobs: teachers first, then each seed's two students once that
seed's teacher is done. About 4 hours of wall time on two GPUs. `GPUS=0` uses one GPU only. Which GPU ran each job is
recorded in `r2s3_out/jobs/`. A rerun of the same command continues where it stopped.

## Send back
Every `r2s3_return_partNN.zip`, into `uploads`.

## If something stops
- `files missing or different from the manifest`: the M&Ms copy is not the one S3-0 read. Send the line.
- `partial run ...` or `partial ... output`: a step was interrupted. Move that folder aside and rerun.
- `CUDA is not available`, `GPU n requested, only m visible` or out of memory: another job holds a GPU. Check
  `nvidia-smi`, then rerun with `GPUS=` set to the free one.
- `a GPU worker failed`: read the `[gpuN]` lines above it; the other worker stops after its current job.
