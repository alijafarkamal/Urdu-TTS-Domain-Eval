"""Score the 60 regenerated Gemini Emotional clips (voice Charon) with every measure of the paper, on CPU.
Also scores the old Gemini Emotional clips with the same code as a check against the published values.
Usage: python charon_score.py REF_DIR NEW_DIR OLD_DIR OUT.csv
  REF_DIR/emot_XX.(wav|flac): natural UrduSER reference; NEW_DIR: Charon clips; OLD_DIR: published Gemini clips (HF dataset).
Measures: MMS-1B-all hypothesis, ECAPA and Resemblyzer cosine to the reference, MCD and Harvest F0 (paper recipe),
and Praat two-pass F0 (0.75 q1 .. 1.5 q3, Hirst) correlation and mean-normalised RMSE in cents.
Whisper and UTMOS come from the separate Kaggle run."""
import sys, os, glob, numpy as np, pandas as pd, librosa, pyworld as pw, pysptk, parselmouth, torch
SR, HOP = 16000, 0.005
REF, NEW, OLD, OUT = sys.argv[1:5]
K = 10 * np.sqrt(2) / np.log(10)

def load(p):
    y, _ = librosa.load(p, sr=SR, mono=True); return y.astype(np.float64)
def find(d, i):
    for e in ('flac', 'wav', 'mp3'):
        if os.path.exists(f'{d}/{i}.{e}'): return f'{d}/{i}.{e}'
def praat(y, n, lo, hi):
    p = parselmouth.Sound(y, SR).to_pitch_ac(time_step=HOP, pitch_floor=lo, pitch_ceiling=hi)
    f, ts = p.selected_array['frequency'], p.xs(); out = np.zeros(n); i = np.round(ts / HOP).astype(int)
    k = (i >= 0) & (i < n); out[i[k]] = f[k]; return out
def feats(y):
    r = {}
    for k, lo, hi in (('h_wide', 50, 800), ('h_male', 65, 300)):
        f0, t = pw.harvest(y, SR, f0_floor=lo, f0_ceil=hi, frame_period=5.0); r[k] = pw.stonemask(y, f0, t, SR)
        if k == 'h_wide': r['mc'] = pysptk.sp2mc(pw.cheaptrick(y, r[k], t, SR), order=24, alpha=0.42)
    n = len(r['h_wide']); w = praat(y, n, 60, 600); v = w[w > 0]
    lo, hi = (max(50, .75 * np.percentile(v, 25)), min(600, 1.5 * np.percentile(v, 75))) if len(v) > 10 else (60, 400)
    r['p_2pass'] = praat(y, n, lo, hi); return r
def f0m(a, b):
    va, vb = a > 0, b > 0; m = va & vb; o = dict(vuv=float((va ^ vb).mean()), n=int(m.sum()))
    if m.sum() < 10: return {**o, 'raw': np.nan, 'norm': np.nan, 'corr': np.nan}
    d = 1200 * np.log2(b[m] / a[m])
    return {**o, 'raw': float(np.sqrt((d ** 2).mean())), 'norm': float(np.sqrt(((d - d.mean()) ** 2).mean())),
            'corr': float(np.corrcoef(np.log(a[m]), np.log(b[m]))[0, 1])}
def pair(fr, fs):
    _, wp = librosa.sequence.dtw(X=fr['mc'][:, 1:].T, Y=fs['mc'][:, 1:].T, metric='euclidean'); wp = wp[::-1]
    d = fr['mc'][wp[:, 0], 1:] - fs['mc'][wp[:, 1], 1:]; o = dict(mcd_db=float(K * np.sqrt((d ** 2).sum(1)).mean()))
    for k in ('h_wide', 'h_male', 'p_2pass'):
        for m, v in f0m(fr[k][wp[:, 0]], fs[k][wp[:, 1]]).items(): o[f'{k}_{m}'] = v
    return o

from transformers import Wav2Vec2ForCTC, AutoProcessor
proc = AutoProcessor.from_pretrained('facebook/mms-1b-all', target_lang='urd-script_arabic')
asr = Wav2Vec2ForCTC.from_pretrained('facebook/mms-1b-all', target_lang='urd-script_arabic', ignore_mismatched_sizes=True).eval()
from speechbrain.inference.speaker import EncoderClassifier
ecapa = EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', savedir='/tmp/ecapa')
from resemblyzer import VoiceEncoder, preprocess_wav
rz = VoiceEncoder('cpu')
def emb(y):
    with torch.no_grad(): e = ecapa.encode_batch(torch.tensor(y, dtype=torch.float32)[None]).squeeze().numpy()
    r = rz.embed_utterance(preprocess_wav(y.astype(np.float32), source_sr=SR)); return e, r
cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

rows = []
for i in [f'emot_{k:02d}' for k in range(60)]:
    rp = find(REF, i)
    if not rp: print('no ref', i); continue
    yr = load(rp); fr = feats(yr); er, rr = emb(yr)
    for tag, d in (('gemini_charon', NEW), ('gemini_old', OLD)):
        p = find(d, i)
        if not p: continue
        y = load(p); fs = feats(y); e, r = emb(y)
        x = proc(y.astype(np.float32), sampling_rate=SR, return_tensors='pt')
        with torch.no_grad(): hyp = proc.decode(asr(**x).logits.argmax(-1)[0])
        rows.append(dict(item=i, version=tag, mms_hyp=hyp, ecapa_cos=cos(er, e), resemblyzer_cos=cos(rr, r), **pair(fr, fs)))
    print(i, flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False); print('done', len(rows))
