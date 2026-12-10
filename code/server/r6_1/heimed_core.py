#!/usr/bin/env python3
"""heimed_core.py -- Chapter 3, R6 step R6-0 (PREREG/PREREG_R6.md, locked 2026-11-18, sha256 ee831f8f...7918).
Numpy, Pillow and gzip only. One reading of HEI-MED's files, shared by the inventory and every later R6 step,
following the dataset's own MATLAB class (misc/Dmed.m getGT, misc/ReadGNDFile.m) as R6 §2 states:
  read_map   (<id>).map.gz: gunzip; 3 int32 (header; values 2 and 3 = width and height); then width x height int32
             in row-major order (MATLAB fills a width x height array column-major, then transposes). Byte order is
             taken as the one under which the header size equals the .jpg size and the body length fits; if neither
             does, ValueError.
  parse_gnd  (<id>).GND: optional 'GNDVERSION2.0 ...' line, then the blob count N, then N blob label lines. Label
             line k describes pixel value k of the map (k = 1..N). The rest of the file is not used.
  parse_meta (<id>).meta: '~Key~Value' tokens (a ':' after the key is allowed).
  ex_mask    pixels whose blob label contains 'exudate' (case-insensitive).
  patient_key (PatientDOB, PatientGender, PatientRace) if all three are present, else 'img:' + id.
Untrusted input: the decompressed size is capped and every value is range-checked."""
import gzip
import re

import numpy as np

MAX_PIX = 40_000_000
EX_RE = re.compile('exudate', re.I)


def read_map(path, shape_hw):
    """Label map (H, W) int32 and the byte order used ('<' or '>'), or ValueError."""
    with gzip.open(path, 'rb') as f:
        raw = f.read(12 + 4 * MAX_PIX + 1)
    if len(raw) < 12:
        raise ValueError(f'{path}: shorter than its 12-byte header')
    for bo in ('<', '>'):
        h = np.frombuffer(raw[:12], bo + 'i4')
        w, hh = int(h[1]), int(h[2])
        if (hh, w) == tuple(shape_hw) and len(raw) == 12 + 4 * w * hh:
            lab = np.frombuffer(raw[12:], bo + 'i4').reshape(hh, w).astype(np.int32)
            return lab, bo, [int(x) for x in h]
    h = np.frombuffer(raw[:12], '<i4')
    raise ValueError(f'{path}: header {list(h)} / {len(raw)} bytes do not fit image size {tuple(shape_hw)} '
                     'in either byte order')


def parse_gnd(path):
    with open(path, 'r', encoding='latin-1') as f:
        lines = [l.rstrip('\r\n') for l in f]
    i = 0
    if lines and lines[0].strip().upper().startswith('GNDVERSION'):
        i = 1
    try:
        n = int(lines[i].strip())
    except (IndexError, ValueError):
        raise ValueError(f'{path}: no blob count on line {i + 1}')
    if n < 0 or i + 1 + n > len(lines):
        raise ValueError(f'{path}: blob count {n} but {len(lines) - i - 1} lines follow')
    return [l.strip() for l in lines[i + 1:i + 1 + n]]


def parse_meta(path):
    with open(path, 'r', encoding='latin-1') as f:
        t = f.read()
    return {k: v.strip() for k, v in re.findall(r'~([A-Za-z]+):?~([^~]*)', t)}


def ex_blob_ids(labels):
    return [k + 1 for k, l in enumerate(labels) if EX_RE.search(l)]


def ex_mask(lab, labels):
    """Boolean exudate mask; ValueError if the map holds a value outside 0..len(labels)."""
    lo, hi = int(lab.min()), int(lab.max())
    if lo < 0 or hi > len(labels):
        raise ValueError(f'map values {lo}..{hi} but {len(labels)} blob labels')
    return np.isin(lab, ex_blob_ids(labels))


def patient_key(meta, img_id):
    v = [meta.get(k, '').strip() for k in ('PatientDOB', 'PatientGender', 'PatientRace')]
    return '|'.join(v) if all(v) else f'img:{img_id}'
