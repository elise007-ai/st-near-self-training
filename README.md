# st-near: code, results and pre-registrations

This repository holds the code, the locked analysis plans and the per-image results for the paper

> Kasereka Kiombwe Elise and Qingling Zhao. *Where to ignore the teacher: a distance-bounded pseudo-label rule for self-training under domain shift in medical image segmentation.* Submitted to Engineering Research Express.

The rule studied, st-near, changes one thing in self-training. A pixel that the teacher scores below 0.5 is left untaught if it lies within R = (1/128) × image side of the teacher's foreground (teacher score q ≥ 128 of 255). Every other pixel below 0.5 is taught as background. The paper compares st-near with st-posonly (every pixel below 0.5 left untaught), plain self-training, a random-ignore control, Mean Teacher and the teacher itself.

The repository contains no images except the six files of the figure 2 example, and no model checkpoints or datasets.

## Folders

| Folder | Contents |
|---|---|
| `code/server/<round>/` | Each round's package as it was run on the GPU server: training, inference and scoring code, the run script `run_*.sh`, a `README_*.md` and the package's own `MANIFEST.sha256` |
| `code/analysis/<round>/` | Local analysis, mock-data tests and package builders. `ANALYSIS_PINS.sha256` pins the analysis scripts; `*_real.log` is the log of the analysis run on the real server return. |
| `code/thesis_scripts/` | Scripts that draw the figures and build the summary tables |
| `prereg/` | The locked analysis plan of each round, `PREREG_<round>.md`, with its SHA-256 lock file. `_A1` files are locked amendments. |
| `results/<round>/` | Analysis outputs: confirmatory tests, verdicts, descriptive tables and their logs |
| `results/thesis_tables/` | Summary tables that the paper's tables are taken from |
| `returns/<round>/` | What the server sent back: run logs, environment records, per-image scores and probability histograms. Probability maps, images and checkpoints stayed on the server. |
| `MANIFEST.sha256` | SHA-256 of every file under `code/`, `prereg/`, `results/` and `returns/` |

The large arrays in the `.npz` files under `returns/` are 1001-bin histograms of predicted probabilities for lesion and non-lesion pixels (arrays `pos` and `neg`). No `.npz` file holds an image.

## Rounds

| Round | Question |
|---|---|
| R0 | Ground-truth inventory of the fundus datasets |
| R1 | Self-training with component-filtered pseudo-labels, DDR to IDRiD |
| R2S0 | Do lesions the teacher misses, taught as background, cause the harm? |
| R2S1 | Can the missed lesions be found without labels (a probability band rule)? |
| R2S2_0, R2S2 | e-ophtha exudate split; st-posonly on e-ophtha |
| R2S3_0, R2S3 | M&Ms roles; no-harm test of st-posonly on cardiac vendor B |
| R3 | Do other views (AdaBN, test-time augmentation, an ensemble) recover the missed lesions? |
| R4 | st-posonly on IDRiD |
| R5_0 | The gate that fixed the radius of st-near, on existing teacher outputs |
| R5_1 | st-near on cardiac vendor A and e-ophtha |
| R6_0, R6_1 | HEI-MED split; st-near on HEI-MED (primary test), baselines, fair thresholds, second backbone |
| R7 | Random-ignore control, Mean Teacher, ground-truth ceiling, radii 1/64 and 1/32, teacher seeds 3 and 4 |
| R7V, R7V2 | Reproduction of the HEI-MED result with exact per-image average precision |
| E4 | st-near against plain self-training on ISIC 2017 dermoscopy |
| E5 | The HEI-MED comparisons with full-precision inference |
| f1_example | The IDRiD example image of figure 2 |

## Where each table and figure comes from

| In the paper | Source |
|---|---|
| Table 1 (radius gate) | `results/r5_0/r5_0_ratios_recomputed.csv` |
| Table 2 (datasets) | `results/thesis_tables/ch_selftraining_T1_datasets.csv` |
| Table 3 (register of tests) | `results/thesis_tables/ch_selftraining_T2_tests.csv`, built from each round's `*_confirmatory.csv` and `*_verdicts.csv` |
| Table 4 (HEI-MED) | `results/r6_1/r6_1_confirmatory.csv`, `results/r7/confirmatory/r7_confirmatory.csv`, `results/r7v/r7v_verdicts.csv` |
| Table 5 (full precision) | `results/e5/e5_verdicts.csv` |
| Table 6 (ties) | `results/thesis_tables/ch_selftraining_band_ap.csv`, `results/thesis_tables/ch_selftraining_sens_r7.csv` |
| Table 7 (pooled and threshold measures) | `results/r7/descriptive/r7_E_fuller_metrics.csv`, `results/r7/descriptive/r7_desc_log.txt` |
| Figure 1 (the rules along one line) | `code/thesis_scripts/ch5_fig_rules_slice.py`; a schematic, no data |
| Figure 2 (IDRiD example) | `code/thesis_scripts/ch5_fig_rules_idrid.py` with `returns/f1_example/` |
| Figure 3 (per-image differences) | `code/thesis_scripts/ch5_fig_per_image.py` with `results/r7v/r7v_per_image.csv` |
| Figure 4 (ties and precision) | `code/thesis_scripts/ch5_fig_band_precision.py` with `results/thesis_tables/ch_selftraining_band_ap.csv` and `results/e5/` |
| Figure 5 (where predictions differ) | `code/thesis_scripts/ch5_fig_mechanism.py` with `results/r7/descriptive/r7_G_mechanism.csv` |

## Data

The datasets are not included. Each is available from its provider under its own terms:

| Dataset | Use in the paper | Terms |
|---|---|---|
| DDR | fundus source | as stated by the provider |
| IDRiD | fundus target | Creative Commons Attribution 4.0 |
| e-ophtha EX | fundus target | non-commercial research use (TeleOphta Consortium) |
| HEI-MED | fundus target (primary test) | non-commercial research use |
| M&Ms | cardiac source and targets (vendors A and B) | as stated by the challenge organisers |
| ISIC 2017 | dermoscopy source and target | as stated by the challenge organisers |

M&Ms and ISIC 2017 were read from the folders distributed with the public SynFoC code release and preprocessed as its data loaders do (see `code/server/r2s3/r2s3_prep.py` and `code/server/e4/e4_isic_prep.py`). No SynFoC code is included here. The six PNG files in `returns/f1_example/` are derived from one IDRiD image (cropped and resized) and its labels, and are redistributed under IDRiD's Creative Commons Attribution 4.0 licence.

## Environment

The server environment, as recorded in the `env.json` files under `returns/`, is Python 3.11.15, PyTorch 2.5.1 with CUDA 12.1 and NumPy 2.4.4, on an NVIDIA GeForce RTX 3090. The code also uses torchvision, SciPy, pandas and Pillow; the figure scripts use matplotlib. `requirements.txt` lists these.

## Reading the code

The files are the exact copies that ran. They were not edited for release, because the run scripts, the plans and the manifests pin them by SHA-256. As a result:

- comments and docstrings refer to the thesis chapter the study first appeared in, to other manuscripts by the same authors, and to internal round names;
- scripts contain the local and server paths they were run with (for example `D:/chapt_3/...` or the server's code folder), which have to be changed to run them elsewhere;
- the server packages expect the datasets in the layout described in each package's `README_*.md`.

To check that a copy of this repository is intact, compare every file with `MANIFEST.sha256`. The files added for the release (`README.md`, `LICENSE`, `CITATION.cff`, `.zenodo.json`, `.gitignore`, `.gitattributes`, `requirements.txt`) are not listed in it.

## Licence

The code, plans and results are released under the Apache License 2.0 (`LICENSE`). The six example images in `returns/f1_example/` are derived from IDRiD and remain under its Creative Commons Attribution 4.0 licence. The datasets themselves remain under their providers' terms. If you use this material, please cite the paper (`CITATION.cff`).
