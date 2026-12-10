#!/usr/bin/env python3
"""pack_s62h.py -- packs a result folder for return as zip parts of at most ~CAP MB each (default 18), leaving out
every 'dumps' folder. Writes MANIFEST.sha256 (sha256 of every packed file) first and puts it in part 1.
Python's zipfile only: no zip or tar binary needed.
USAGE: python3 pack_s62h.py <result dir> <output prefix> [cap MB]
       -> <output prefix>_part01.zip, _part02.zip, ..."""
import hashlib, os, sys, zipfile

root, prefix = os.path.abspath(sys.argv[1]), sys.argv[2]
cap = float(sys.argv[3]) if len(sys.argv) > 3 else 18.0
top = os.path.basename(root.rstrip(os.sep))
files = []
for dp, dn, fn in os.walk(root):
    dn[:] = sorted(d for d in dn if d != 'dumps')
    for f in sorted(fn):
        r = os.path.relpath(os.path.join(dp, f), root)
        if r != 'MANIFEST.sha256' and not f.endswith('.zip'):
            files.append(r)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


with open(os.path.join(root, 'MANIFEST.sha256'), 'w') as m:
    for r in files:
        m.write(f'{sha(os.path.join(root, r))}  {r}\n')
files = ['MANIFEST.sha256'] + files
parts, zf, n = [], None, 0
for r in files:
    if zf is None or zf.fp.tell() > cap * 2 ** 20:
        if zf is not None:
            zf.close()
        n += 1
        parts.append(f'{prefix}_part{n:02d}.zip')
        zf = zipfile.ZipFile(parts[-1], 'w', zipfile.ZIP_DEFLATED, compresslevel=6)
    zf.write(os.path.join(root, r), arcname=os.path.join(top, r))
zf.close()
print(f'[pack] {len(files)} files (dumps left out) in {len(parts)} part(s):')
for p in parts:
    print(f'  {os.path.getsize(p) / 2 ** 20:6.1f} MB  {p}')
