#!/usr/bin/env python3
"""patch_analyse_lowmem.py -- makes analyse_r2s1_lowmem.py, a COPY of analyse_r2s1.py whose §3 check-pseudo-label
loop reads the per-image results of recompute_check_r2s1.py (sys.argv[6]) instead of recomputing in-process, which
does not fit in this machine's free memory. The original is checked by sha256 first and never edited; the edit is
applied at an anchor that must occur exactly once. Nothing else changes.
USAGE: python -I patch_analyse_lowmem.py <analyse_r2s1.py> <out .py>"""
import hashlib
import os
import sys

src, dst = sys.argv[1:3]
WANT = 'b8a25ed144b484eb1163b814bbeffc5a5026a65b622b69768706e631907b5557'
t = open(src, 'rb').read()
if hashlib.sha256(t).hexdigest() != WANT:
    sys.exit('STOP: analyse_r2s1.py is not the recorded version')
if os.path.exists(dst):
    sys.exit(f'STOP: {dst} exists')
t = t.decode('utf-8')
OLD = """    for f in sorted(glob.glob(os.path.join(ck, 'prob', '*.png'))):
        prob = C.dequant(C.read_png(f))
        for arm in ('band', 'acp'):
            got = C.read_png(os.path.join(ck, arm, os.path.basename(f)))
            mine, _ = P.build(prob, arm, ops_srv, cfg['band_lo'][arm])
            nchk += 1
            nbad += int(not np.array_equal(got, mine))
"""
NEW = """    for f in sorted(glob.glob(os.path.join(ck, 'prob', '*.png'))):
        # LOWMEM COPY: result of recompute_check_r2s1.py for this image (same build() and comparison, own process)
        j = json.load(open(os.path.join(sys.argv[6], f'seed{s}_{os.path.splitext(os.path.basename(f))[0]}.json')))
        for arm in ('band', 'acp'):
            nchk += 1
            nbad += int(not j[arm])
"""
if t.count(OLD) != 1:
    sys.exit(f'STOP: anchor found {t.count(OLD)} times, want 1')
t = t.replace(OLD, NEW)
t = t.replace('USAGE: python -I analyse_r2s1.py <r2s1_out> <R1 r1_out> <stage 0 r2s0_out> <out dir> <shipped package dir>',
              'USAGE: python -I analyse_r2s1_lowmem.py <r2s1_out> <R1 r1_out> <stage 0 r2s0_out> <out dir> '
              '<shipped package dir> <recompute result dir>\nLOWMEM COPY of analyse_r2s1.py (sha256 b8a25ed1...5557), '
              'made by patch_analyse_lowmem.py.', 1)
with open(dst, 'x', encoding='utf-8', newline='\n') as f:
    f.write(t)
print(f'wrote {dst} sha256 {hashlib.sha256(t.encode()).hexdigest()}')
