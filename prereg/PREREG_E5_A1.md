# PREREG_E5 amendment A1 (2026-12-04, after a run that read no image, before any E5 result exists)

Governs together with `PREREG/PREREG_E5.md` (sha256 a5010f7a...). Later text governs where they differ.

## A1.1 What happened
The first server run (2026-11-30 13:07 +08:00, console `e5_console.txt`) stopped all four workers at gate 2 within
six seconds, on teacher seeds 0 to 3, with "model holds non-float32 parameters {'torch.int64': 18}". No image was
read, no probability was computed and no output file was written; the `fine/` folder of the return is empty.

## A1.2 Cause
The locked gate 2 reads: "Every parameter of each loaded model must be float32." The package implemented it over
`named_parameters()` **and** `named_buffers()`. The pinned U-Net has nine double-convolution blocks with two BatchNorm
layers each; every BatchNorm layer holds one int64 buffer, `num_batches_tracked`, a step counter that is not a
parameter and never enters the forward pass in eval mode. 9 x 2 = 18, the count in the log. The stop therefore comes
from the package checking more than the locked rule, not from any half-precision weight.

## A1.3 Correction
Gate 2 is checked on every parameter and every floating-point buffer (BatchNorm running mean and variance), which
must all be float32. Integer buffers are recorded in each run's json (`integer_buffers`) and do not fail the gate.
This is the locked rule plus the floating buffers, which are stricter than it, so the gate is not weakened.

No hypothesis, endpoint, arm, run, pin, test, threshold or decision rule changes. Gate 4 (the precision actually
changed) is unchanged and still decides whether anything is read as evidence.
