"""Extract WORLD F0 + mel-cepstra for every clip, with two F0 search ranges.
Same settings as eval/run_eval_main.py (16 kHz, Harvest+StoneMask, CheapTrick, order 24, alpha 0.42, 5 ms).
Range 'wide' = 50-800 Hz (paper). Range 'male' = 65-300 Hz (editor's request)."""
import sys, os, glob, pickle, numpy as np, librosa, pyworld as pw, pysptk
from multiprocessing import Pool
SR = 16000
ROOT = sys.argv[1]; OUT = sys.argv[2]
RANGES = {'wide': (50, 800), 'male': (65, 300)}

def one(f):
    y, _ = librosa.load(f, sr=SR, mono=True)
    y = y.astype(np.float64)
    res = {}
    for k, (lo, hi) in RANGES.items():
        f0, t = pw.harvest(y, SR, f0_floor=lo, f0_ceil=hi, frame_period=5.0)
        f0 = pw.stonemask(y, f0, t, SR)
        res[k] = f0.astype(np.float32)
        if k == 'wide':
            sp = pw.cheaptrick(y, f0, t, SR)
            res['mc'] = pysptk.sp2mc(sp, order=24, alpha=0.42).astype(np.float32)
    return os.path.relpath(f, ROOT), res

if __name__ == '__main__':
    files = sorted(glob.glob(ROOT + '/*/*.flac'))
    with Pool(4) as p:
        out = dict(p.imap_unordered(one, files, chunksize=4))
    pickle.dump(out, open(OUT, 'wb'))
    print('done', len(out))
