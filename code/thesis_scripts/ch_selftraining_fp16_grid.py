"""How many probabilities the half-precision forward pass can express above 0.999 (Chapter 5, Section N.10.2).

The network's output is float16; the probability is the float32 logistic function of it. So the attainable
probabilities are sigmoid(float32(h)) over the float16 grid h. Counts them in [0.999, 1], and, when a returned
value table is given, checks that every value it holds above 0.999 is one of them.

Usage: python -I ch_selftraining_fp16_grid.py [<values.npz> ...]
Prints the counts and, per file, the number of values above 0.999 and how many are off the grid.
"""
import sys

sys.path.insert(0, __file__.rsplit('\\', 2)[0] + '\\CODE\\_lib')
import numpy as np

LO = 0.999

# every finite positive float16 (a probability above 0.999 needs a positive logit)
bits = np.arange(0, 0x7C00, dtype=np.uint16)
h = bits.view(np.float16).astype(np.float32)
h = h[np.isfinite(h)]
p = (1.0 / (1.0 + np.exp(-h.astype(np.float64)))).astype(np.float32)
grid = np.unique(p[p >= LO])
print('float16 values representable in [%.3f, 1]: %d' % (LO, np.unique(h.astype(np.float16)[(h >= LO) & (h <= 1.0)]).size))
print('probabilities attainable from a float16 output in [%.3f, 1]: %d' % (LO, grid.size))
# float32 values in [LO, 1]: the bit patterns of positive floats are ordered, so count the integers between them
lo_bits = np.array([np.float32(LO)]).view(np.uint32)[0]
hi_bits = np.array([np.float32(1.0)]).view(np.uint32)[0]
print('float32 values in [%.3f, 1]: %d' % (LO, int(hi_bits) - int(lo_bits) + 1))

for path in sys.argv[1:]:
    z = np.load(path)
    key = 'value' if 'value' in z else list(z.keys())[0]
    v = np.asarray(z[key], dtype=np.float32)
    top = np.unique(v[v >= LO])
    # distance from each returned value to the nearest grid value, in float32 steps (ulps). The grid is computed
    # with numpy's exp and the server used torch's sigmoid, so agreement is expected only to the last bit.
    gb = np.array(grid).view(np.uint32).astype(np.int64)
    tb = np.array(top).view(np.uint32).astype(np.int64)
    j = np.clip(np.searchsorted(gb, tb), 1, gb.size - 1)
    near = np.where(np.abs(tb - gb[j - 1]) <= np.abs(tb - gb[j]), j - 1, j)
    ulp = np.abs(tb - gb[near])
    print('%s: %d distinct values >= %.3f on %d grid cells (%.1f%% of the %d the grid allows); '
          'off the grid by more than one float32 step: %d (max %d steps)'
          % (path, top.size, LO, np.unique(near[ulp <= 1]).size, 100.0 * np.unique(near[ulp <= 1]).size / grid.size,
             grid.size, int((ulp > 1).sum()), int(ulp.max())))
