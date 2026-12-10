# R0: ground-truth inventory for the retinal transfer test (Chapter 3)

No model and no GPU. This reads only the ground-truth masks of DDR and IDRiD, to decide which lesion types and input
size the retinal test can use before it is pre-registered. It reports:
- how many lesions each image holds at native size, 1024 px and 512 px;
- how much keep-largest would destroy even with a perfect prediction (lesion recall and area kept).

## 1. Download the data (any machine with internet; then copy to the server)
- **DDR** (CC BY-NC-SA 4.0, Li et al., *Information Sciences* 2019): https://github.com/nkicsl/DDR-dataset gives
  Google Drive and Baidu links. The download is 10 zip chunks: `cat DDR-dataset.zip.0* > DDR-dataset.zip && unzip
  DDR-dataset.zip`. Use the `lesion_segmentation` folder (757 images; official split 383 / 149 / 225).
- **IDRiD** (CC BY 4.0): https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid,
  part "A. Segmentation" (81 images). It is also mirrored on Zenodo, record 17219542.

Each dataset goes in its own new folder. Nothing in them is run.

## 2. Run (CPU, a few minutes)
```bash
DRY=1 DDR=/path/to/DDR/lesion_segmentation IDRID="/path/to/A. Segmentation" bash r0_pkg/run_r0.sh
```
It must end with `[dry] smoke run OK`. Then:
```bash
DDR=/path/to/DDR/lesion_segmentation IDRID="/path/to/A. Segmentation" bash r0_pkg/run_r0.sh
```

## 3. Send back
Every `r0_return_partNN.zip`. Put them in `uploads`.

## If something stops
- `STOP: no image had a mask`: the folder layout differs from what the script recognises. Send `r0_out/r0_files.csv`
  if it exists, or the output of `find "$DDR" | head -50`.
