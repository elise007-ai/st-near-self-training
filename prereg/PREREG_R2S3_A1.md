# PREREG_R2S3 amendment A1 (DRAFT, NOT LOCKED), 2026-11-17

Amends `PREREG/PREREG_R2S3.md` (locked 2026-11-16, sha256
16310e6ac14dec1cf09d73eed3609eaf7cb8940a9d127bf1dcedc1569f669ee4). The locked file is not edited.

## A1.1 What went wrong
§3 fixes the case unit as "the shared prefix if one exists, else the image". The S3-0 script made this operational
as the stem minus a trailing `[_-]?\d+`. M&Ms stems are six digits with no separator (for example `076001`). The
lazy regex therefore kept only the first digit as the "case". The run reported 1 vendorB test case and set abort
S3-A0. That abort is an artefact of the rule, not a property of the data.

## A1.2 Evidence (S3-0 return, read-only; no model output exists for M&Ms in this chapter)
- All 4 310 stems are 6 digits. The first 3 digits take contiguous ranges per folder: vendorA train 000-075, test
  076-094; vendorB train 000-099, test 100-124; vendorC and vendorD train 000-039, test 040-049.
- Grouping by the first 3 digits gives 320 groups, none with mixed image sizes. Grouping by 2 digits mixes sizes in
  32 of 34 groups. Grouping by 4 digits splits most groups in two, along the two slice-number runs.
- Within each 3-digit group the last 3 digits form two contiguous runs in 318 of 320 groups, consistent with one
  subject's two cardiac phases. The other two (vendorA train 041 and 064) have two clusters of slice numbers with
  single missing slices inside them, so they split into 4 and 6 runs; they are still one subject each.
- 3-digit IDs do not overlap between train and test in any vendor.

## A1.3 Change
The case unit is the first 3 digits of the 6-digit stem (the subject). Every other rule in §3 to §7 is unchanged:
source validation = smallest 10 % of A/C/D train cases by sha256("12345:" + vendor/case), the overlap STOP, abort
S3-A0 below 20 vendorB test cases, and the analysis unit for §5 (per-case means over that case's slices).

## A1.4 Result under the change (provisional until this amendment is locked)
| Role | Cases | Slices |
|---|---|---|
| source_train | 140 | 1 890 |
| source_val | 16 | 215 |
| source_test | 39 | 538 |
| pool (vendorB train) | 100 | 1 342 |
| target_test (vendorB test) | 25 | 325 |

vendorB train/test overlap: 0. vendorB test cases: 25, so S3-A0 passes. Masks: 0 bad of 4 310; no empty masks.
Roles derived by `CODE/r2s3_build/derive_roles_a1.py` from the returned `mnms_files.csv`; output in
`RESULTS/r2s3_0_a1_provisional/`. No rerun on the server is needed: the change touches the grouping only, and the
per-image inventory and manifest are unchanged.

## A1.5 Bias check
The rule was chosen from file names, sizes and slice numbers only. No prediction, metric or training result for
M&Ms has been produced in this chapter. With 25 test cases the test has fewer units than §5 assumed; §5's
non-inferiority test and margin stay as locked.
