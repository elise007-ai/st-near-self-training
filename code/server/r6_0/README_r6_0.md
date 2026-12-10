# R6 step R6-0: HEI-MED inventory and frozen split (Chapter 3)

Step R6-0 of `PREREG/PREREG_R6.md` (locked 2026-11-18, sha256
`ee831f8f9d1fa68a0e99917bb9ac7bdb0a43e21d87c7d584698b491a5a467918`). CPU only, ground truth only, no model, a few
minutes.

HEI-MED (Giancardo et al., Medical Image Analysis 16(1):216-226, 2012) may be used for non-commercial research only,
and publications must cite that paper. It is not redistributed: the return holds counts, the split and file hashes.

The script decodes each image's lesion label map the way the dataset's own MATLAB class does, keeps the blobs
labelled as exudates, groups images into patients, freezes the pool / test split, and checks that at least 20 test
images hold exudates.

## Get the data (on the server)
```bash
cd /opt/data/private/data && git clone --depth 1 https://github.com/lgiancaUTH/HEI-MED
```
If `git` cannot reach GitHub from the server, download the repository zip elsewhere and copy it over. The folder you
need is `HEI-MED/DMED`.

## Run
```bash
DRY=1 HEIMED=/opt/data/private/data/HEI-MED/DMED bash r6_0_pkg/run_r6_0.sh
```
It must end with `[dry] smoke run OK`. Then:
```bash
HEIMED=/opt/data/private/data/HEI-MED/DMED bash r6_0_pkg/run_r6_0.sh
```

## Send back
Every `r6_0_return_partNN.zip`, into `uploads`. It is packed whatever the gate says.

## If something stops
- `no .jpg in ...`: `HEIMED` points at the repository top, not at `DMED`. Add `/DMED`.
- A clone with only small `.jpg` files of about 130 bytes: Git LFS pointers, not images. Send `ls -la` of a few files.
