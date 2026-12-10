#!/usr/bin/env python3
"""patch_r7_score.py -- makes r7_mnms_score.py, a COPY of the pinned R6-1 scorer r6_mnms_score.py, for R7. The original
is checked by sha256 first and never edited. Anchors must occur exactly the stated number of times. With R7_SCORE_TAGS
and R7_SCORE_NAME unset the copy behaves as the original (tags st-b1, st-b2, st-b3; score_done.json; check_score/):
  1. TAGS from R7_SCORE_TAGS (comma list) when set; SUF = R7_SCORE_NAME ('' default)
  2. score_done<SUF>.json and check_score<SUF>/ so that several named calls can share one scores/ folder
  3. with SUF set, scores/ may already exist (each CSV is still created exclusively, so nothing is overwritten)
USAGE: python -I -B patch_r7_score.py <server/r6_1/r6_mnms_score.py> <out .py>"""
import difflib
import hashlib
import os
import sys

src, dst = sys.argv[1:3]
WANT = '024faffda1349b9ade11c5e09cecc85b7bfc0eac795bc45a0798d8cf687d7e05'
t = open(src, 'rb').read()
if hashlib.sha256(t).hexdigest() != WANT:
    sys.exit('STOP: r6_mnms_score.py is not the pinned R6-1 version')
if os.path.exists(dst):
    sys.exit(f'STOP: {dst} exists')
t = t.decode('utf-8')
E = [
    ("TAGS = ('st-b1', 'st-b2', 'st-b3')  # R6 COPY (patch_r6_1_score.py): the M&Ms baselines\n",
     "TAGS = ('st-b1', 'st-b2', 'st-b3')  # R6 COPY (patch_r6_1_score.py): the M&Ms baselines\n"
     "if os.environ.get('R7_SCORE_TAGS'):  # R7 COPY (patch_r7_score.py)\n"
     "    TAGS = tuple(os.environ['R7_SCORE_TAGS'].split(','))\n"
     "SUF = os.environ.get('R7_SCORE_NAME', '')  # R7 COPY\n", 1),
    ("    fin = os.path.join(a.out, 'score_done.json')\n",
     "    fin = os.path.join(a.out, f'score_done{SUF}.json')  # R7 COPY\n", 1),
    ("    part = [p for p in ('scores', 'check_score') if os.path.exists(os.path.join(a.out, p))]\n",
     "    part = [p for p in (('scores', 'check_score') if not SUF else ('check_score' + SUF,))  # R7 COPY\n"
     "            if os.path.exists(os.path.join(a.out, p))]\n", 1),
    ("    os.makedirs(os.path.join(a.out, 'scores'))\n",
     "    os.makedirs(os.path.join(a.out, 'scores'), exist_ok=bool(SUF))  # R7 COPY\n", 1),
    ("        d = os.path.join(a.out, 'check_score', st)\n",
     "        d = os.path.join(a.out, 'check_score' + SUF, st)  # R7 COPY\n", 1),
]
u = t
for old, new, k in E:
    if u.count(old) != k:
        sys.exit(f'STOP: anchor {old.strip()[:60]!r} found {u.count(old)} times, want {k}')
    u = u.replace(old, new)
with open(dst, 'x', encoding='utf-8', newline='\n') as f:
    f.write(u)
print(''.join(difflib.unified_diff(t.splitlines(True), u.splitlines(True), 'r6_mnms_score.py', 'r7_mnms_score.py', n=0)))
print(f'wrote {dst} sha256 {hashlib.sha256(u.encode()).hexdigest()}')
