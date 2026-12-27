"""Natural-vs-natural floor on FLEURS: same sentence, different speaker (editor Major Issue 4)."""
import sys, pickle, json, numpy as np, pandas as pd
sys.argv = [sys.argv[0], '/tmp/fleurs/wav', '/tmp/fleurs/feats.pkl'] + sys.argv[1:]
exec(open('/home/user/exp/feats.py').read().split("if __name__")[0])
from multiprocessing import Pool
import glob, librosa
files = sorted(glob.glob('/tmp/fleurs/wav/train/*.wav'))
with Pool(4) as p: G = dict(p.map(one, files))
G = {k.split('/')[-1]: v for k, v in G.items()}
F = pickle.load(open('/tmp/feats.pkl', 'rb'))
m = pd.read_csv('/tmp/fleurs/match.csv').dropna(subset=['1'])
K = 10 * np.sqrt(2) / np.log(10)
def pair(A, B, key='wide'):
    _, wp = librosa.sequence.dtw(A['mc'][:, 1:].T, B['mc'][:, 1:].T, metric='euclidean'); wp = wp[::-1]
    d = A['mc'][wp[:, 0], 1:] - B['mc'][wp[:, 1], 1:]; mcd = K * np.mean(np.sqrt((d ** 2).sum(1)))
    x, y = A[key][wp[:, 0]], B[key][wp[:, 1]]; v = (x > 0) & (y > 0)
    c = 1200 * np.log2(y[v] / x[v]); return dict(mcd_db=mcd, f0_meannorm=float(np.sqrt(np.mean((c - c.mean()) ** 2))), vuv_error=float(np.mean((x > 0) != (y > 0))))
rows = []
for item, g in m.groupby('item'):
    ref = F[f'ref/{item}.flac']
    d = {f: pair(ref, G[f])['mcd_db'] for f in g['1']}
    own = min(d, key=d.get)            # the FLEURS file that is our reference (near-zero distance)
    for r in g.itertuples():
        f = r._10 if False else getattr(r, '_9', None)
    for f, gender in zip(g['1'], g['6']):
        if f == own: continue
        for key in ['wide', 'male']:
            rows.append(dict(item=item, other=f, other_gender=gender, range=key, own_mcd_check=d[own], **pair(ref, G[f], key)))
    for s in ['edgetts', 'gemini', 'mmstts', 'indic_parler']:
        for key in ['wide', 'male']:
            rows.append(dict(item=item, other=s, other_gender='SYNTH', range=key, own_mcd_check=d[own], **pair(ref, F[f'{s}/{item}.flac'], key)))
df = pd.DataFrame(rows); df.to_csv(sys.argv[3] + '/e1b_fleurs_natural_floor.csv', index=False)
items_nat = df[df.other_gender != 'SYNTH'].item.unique()
sub = df[df.item.isin(items_nat)]
print('own-match MCD max', df.own_mcd_check.max(), 'items with a 2nd recording', len(items_nat))
print(sub.groupby(['range', 'other_gender'])[['mcd_db', 'f0_meannorm', 'vuv_error']].agg(['mean', 'count']).round(2))
