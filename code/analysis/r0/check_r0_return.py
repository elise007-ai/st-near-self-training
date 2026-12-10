#!/usr/bin/env python3
"""check_r0_return.py -- adjudicate the R0 return (ground-truth inventory, DDR and IDRiD). CPU, reads CSVs only.
1. file classification: counts per dataset x kind x split x lesion; lists anything not image/mask
2. split counts (DDR expected 383/149/225; IDRiD expected 54/27)
3. recomputes r0_summary.csv from r0_masks.csv (pandas, independent of the server code) and compares
4. prints the decision table: per dataset/lesion/size on the image-level split used later
USAGE: python -I check_r0_return.py <r0_out dir> <out dir>"""
import os
import sys

import numpy as np
import pandas as pd

src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
F = pd.read_csv(os.path.join(src, 'r0_files.csv'), keep_default_na=False)
M = pd.read_csv(os.path.join(src, 'r0_masks.csv'))
S = pd.read_csv(os.path.join(src, 'r0_summary.csv'))
fails = []

print('== 1. file classification')
print(F.groupby(['dataset', 'kind', 'split', 'lesion']).size().to_string())
odd = F[~F.kind.isin(['image', 'mask'])]
print(f'non image/mask files: {len(odd)}')
print(odd.head(40).to_string())

print('\n== 2. images per split')
im = F[F.kind == 'image'].groupby(['dataset', 'split']).size()
print(im.to_string())
exp = {('ddr', 'train'): 383, ('ddr', 'valid'): 149, ('ddr', 'test'): 225, ('idrid', 'train'): 54,
       ('idrid', 'test'): 27}
for k, v in exp.items():
    if im.get(k, 0) != v:
        fails.append(f'split {k}: {im.get(k, 0)} != {v}')
print('mask_matches_image == 0 rows:', int((M.mask_matches_image == 0).sum()))
print('mask_unique_values (single lesions):', M[M.mask_unique_values >= 0].mask_unique_values.value_counts().to_dict())
print('image sizes:', M.groupby('dataset').apply(lambda g: sorted({(w, h) for w, h in zip(g.img_w, g.img_h)})).to_dict())

print('\n== 3. summary recomputed')
rec = []
for key, g in M.groupby(['dataset', 'split', 'lesion', 'size']):
    nc = g.n_comp.to_numpy()
    pos = g[g.n_comp > 0]
    p = nc[nc > 0]
    rec.append(dict(dataset=key[0], split=key[1], lesion=key[2], size=str(key[3]), n_images=len(g),
                    n_with_lesion=len(pos), total_components=int(nc.sum()),
                    median_comp=np.median(p) if len(p) else np.nan,
                    p90_comp=np.percentile(p, 90) if len(p) else np.nan,
                    share_multi=np.mean(p > 1) if len(p) else np.nan,
                    mean_largest_frac=pos.largest_frac.mean() if len(pos) else np.nan,
                    mean_recall_lcc=pos.recall_lcc.mean() if len(pos) else np.nan,
                    share_comp_le4=g.n_le4.sum() / max(1, nc.sum()),
                    share_comp_le16=g.n_le16.sum() / max(1, nc.sum()),
                    n_mask_size_mismatch=int((1 - g.mask_matches_image).sum())))
R = pd.DataFrame(rec)
S['size'] = S['size'].astype(str)
J = S.merge(R, on=['dataset', 'split', 'lesion', 'size'], suffixes=('_srv', '_loc'), how='outer', indicator=True)
if (J._merge != 'both').any():
    fails.append(f'summary keys differ: {(J._merge != "both").sum()}')
maxd = 0.0
for c in [c for c in R.columns if c not in ('dataset', 'split', 'lesion', 'size')]:
    a, b = J[c + '_srv'].to_numpy(float), J[c + '_loc'].to_numpy(float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        fails.append(f'NaN pattern differs in {c}')
    ok = ~np.isnan(a)
    d = float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0
    maxd = max(maxd, d)
print(f'{len(J)} summary rows compared, max |diff| {maxd:.3g}')
if maxd > 1e-9:
    fails.append(f'summary max diff {maxd}')
# internal consistency: unions never have fewer pixels than parts
w = M.pivot_table(index=['dataset', 'split', 'image', 'size'], columns='lesion', values='area')
for u, parts in (('HE+EX', ['HE', 'EX']), ('ALL', ['MA', 'HE', 'EX', 'SE'])):
    sub = w.dropna(subset=[u] + parts)
    bad = (sub[u] < sub[parts].max(1)) | (sub[u] > sub[parts].sum(1))
    print(f'{u}: {len(sub)} rows, area bound violations {int(bad.sum())}')
    if bad.any():
        fails.append(f'{u} area bounds')

print('\n== 4. decision table (pooled over splits per dataset)')
rows = []
for key, g in M.groupby(['dataset', 'lesion', 'size']):
    pos = g[g.n_comp > 0]
    nat = M[(M.dataset == key[0]) & (M.lesion == key[1]) & (M['size'].astype(str) == 'native')]
    rows.append(dict(dataset=key[0], lesion=key[1], size=str(key[2]), n_img=len(g), n_pos=len(pos),
                     comps=int(g.n_comp.sum()), comps_native=int(nat.n_comp.sum()),
                     kept_vs_native=g.n_comp.sum() / max(1, nat.n_comp.sum()),
                     median_comp=pos.n_comp.median(), share_multi=(pos.n_comp > 1).mean(),
                     recall_lcc=pos.recall_lcc.mean(), area_lcc=pos.largest_frac.mean(),
                     le4=g.n_le4.sum() / max(1, g.n_comp.sum()), le16=g.n_le16.sum() / max(1, g.n_comp.sum())))
D = pd.DataFrame(rows)
D['size'] = pd.Categorical(D['size'], ['native', '1024', '512'])
D = D.sort_values(['dataset', 'lesion', 'size'])
pd.set_option('display.width', 250)
print(D.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
D.to_csv(os.path.join(out, 'r0_decision_table.csv'), index=False)
R.to_csv(os.path.join(out, 'r0_summary_recomputed.csv'), index=False)
print('\nRESULT:', 'PASS' if not fails else 'FAIL ' + '; '.join(fails))
