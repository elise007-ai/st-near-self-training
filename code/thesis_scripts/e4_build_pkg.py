'''e4_build_pkg.py -- freezes SERVER/e4_pkg: checks the six pinned Chapter 5 files against e4_config.json, compiles
every Python file (syntax), rejects CR line endings, writes MANIFEST.sha256 (sorted, two-space format for sha256sum -c) and zips
the folder to SERVER/e4_pkg.zip with the e4_pkg/ prefix, deterministic timestamps. Prints the zip sha256.
USAGE: python -X utf8 CODE/e4_build_pkg.py'''
import hashlib
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, 'SERVER', 'e4_pkg')
ZIP = os.path.join(ROOT, 'SERVER', 'e4_pkg.zip')
NL = chr(10)


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


cfg = json.load(open(os.path.join(PKG, 'e4_config.json'), encoding='utf-8'))
for f, h in cfg['pins'].items():
    got = sha(os.path.join(PKG, f))
    if got != h:
        sys.exit('STOP: %s is %s, pinned %s' % (f, got, h))
    print('pin OK  %s' % f)
names = sorted(n for n in os.listdir(PKG) if os.path.isfile(os.path.join(PKG, n)) and n != 'MANIFEST.sha256')
for n in names:
    b = open(os.path.join(PKG, n), 'rb').read()
    if b'\r' in b:
        sys.exit('STOP: CR in ' + n)
    if n.endswith('.py'):
        compile(b.decode('utf-8'), n, 'exec')   # syntax check without writing a .pyc
for d in ('__pycache__',):
    if os.path.isdir(os.path.join(PKG, d)):
        sys.exit('STOP: remove ' + d)
man = ['%s  %s' % (sha(os.path.join(PKG, n)), n) for n in names]
open(os.path.join(PKG, 'MANIFEST.sha256'), 'w', encoding='utf-8', newline=NL).write(NL.join(man) + NL)
print('MANIFEST.sha256: %d files' % len(names))
if os.path.exists(ZIP):
    os.remove(ZIP)
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for n in ['MANIFEST.sha256'] + names:
        zi = zipfile.ZipInfo('e4_pkg/' + n, date_time=(2026, 11, 28, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = (0o755 if n.endswith('.sh') else 0o644) << 16
        z.writestr(zi, open(os.path.join(PKG, n), 'rb').read())
print('%s  %s  (%d bytes)' % (sha(ZIP), os.path.relpath(ZIP, ROOT), os.path.getsize(ZIP)))
