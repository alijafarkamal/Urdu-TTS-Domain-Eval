"""F0/MCD floor and pitch-range checks (editor Major Issue 4 and Table 9 minor issue).
Same DTW/MCD/F0 definitions as eval/run_eval_main.py stage_mcd_f0."""
import sys, json, itertools, pickle, numpy as np, pandas as pd, librosa
from scipy import stats
F = pickle.load(open(sys.argv[1], 'rb')); R = sys.argv[2]; OUT = sys.argv[3]
sent = pd.read_csv(R + '/data/sentences.csv')
old = pd.read_csv(R + '/results/mcd_f0_per_file.csv')
SYS = ['edgetts', 'gemini', 'mmstts', 'indic_parler']
K = 10 * np.sqrt(2) / np.log(10)
BAD = {('gemini', 'conv_46')}  # bundle copy is the old silent clip; the fixed one is only on Hugging Face

def jump_rate(f0):
    v = (f0[:-1] > 0) & (f0[1:] > 0)
    if v.sum() == 0: return np.nan
    j = np.abs(1200 * np.log2(f0[1:][v] / f0[:-1][v]))
    return float(np.mean(j > 700))

def pair(a, b, key):
    mca, mcb = F[a]['mc'], F[b]['mc']
    _, wp = librosa.sequence.dtw(mca[:, 1:].T, mcb[:, 1:].T, metric='euclidean'); wp = wp[::-1]
    n = min(len(F[a][key]), len(mca)), min(len(F[b][key]), len(mcb))
    wp = wp[(wp[:, 0] < n[0]) & (wp[:, 1] < n[1])]
    d = mca[wp[:, 0], 1:] - mcb[wp[:, 1], 1:]
    mcd = K * np.mean(np.sqrt((d ** 2).sum(1)))
    x, y = F[a][key][wp[:, 0]], F[b][key][wp[:, 1]]
    v = (x > 0) & (y > 0)
    out = dict(mcd_db=mcd, vuv_error=float(np.mean((x > 0) != (y > 0))), n_voiced=int(v.sum()))
    if v.sum() > 10:
        c = 1200 * np.log2(y[v] / x[v]); cn = c - c.mean()
        gross = np.abs(c - np.median(c)) > 600          # frames more than half an octave off the median offset
        out.update(f0_raw=float(np.sqrt(np.mean(c ** 2))), f0_meannorm=float(np.sqrt(np.mean(cn ** 2))),
                   gross_share=float(gross.mean()),
                   f0_meannorm_robust=float(np.sqrt(np.mean((c[~gross] - c[~gross].mean()) ** 2))) if (~gross).sum() > 10 else np.nan)
    return out

rows = []
for s in sent.itertuples():
    ref = f'ref/{s.item}.flac'
    for sysn in SYS:
        if (sysn, s.item) in BAD: continue
        syn = f'{sysn}/{s.item}.flac'
        for key in ['wide', 'male']:
            rows.append(dict(cond='natural_vs_synthetic', range=key, a='natural', b=sysn, item=s.item, domain=s.domain, emotion=s.emotion, **pair(ref, syn, key)))
    for a, b in itertools.combinations(SYS, 2):
        if (a, s.item) in BAD or (b, s.item) in BAD: continue
        for key in ['wide', 'male']:
            rows.append(dict(cond='synthetic_vs_synthetic', range=key, a=a, b=b, item=s.item, domain=s.domain, emotion=s.emotion, **pair(f'{a}/{s.item}.flac', f'{b}/{s.item}.flac', key)))
df = pd.DataFrame(rows); df.to_csv(OUT + '/e1_f0_mcd_pairs.csv', index=False)

# octave-jump rate per track, per range
jr = []
for f, d in F.items():
    sysn, item = f.split('/')[0], f.split('/')[1].replace('.flac', '')
    for key in ['wide', 'male']: jr.append(dict(system=sysn, item=item, range=key, jump_rate=jump_rate(d[key]), voiced_share=float(np.mean(d[key] > 0))))
jr = pd.DataFrame(jr).merge(sent[['item', 'domain']], on='item'); jr.to_csv(OUT + '/e1_octave_jumps.csv', index=False)

res = {}
# reproduction check against the published per-file table
chk = df[(df.cond == 'natural_vs_synthetic') & (df.range == 'wide')].merge(old, left_on=['item', 'b'], right_on=['item', 'system'], suffixes=('', '_pub'))
res['repro_max_abs_diff'] = dict(mcd=float((chk.mcd_db - chk.mcd_db_pub).abs().max()), f0_meannorm=float((chk.f0_meannorm - chk.f0_rmse_cents_meannorm).abs().max()), n=len(chk))

def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; rng = np.random.default_rng(0)
    bs = rng.choice(x, (2000, len(x))).mean(1); return [round(float(x.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
M = ['mcd_db', 'f0_meannorm', 'f0_meannorm_robust', 'gross_share', 'vuv_error']
summ = df.groupby(['cond', 'range', 'domain'])[M].mean().round(3)
res['by_cond_range_domain'] = {f'{k[0]}|{k[1]}|{k[2]}': v for k, v in summ.to_dict('index').items()}
res['by_cond_range_overall'] = {f'{k[0]}|{k[1]}': v for k, v in df.groupby(['cond', 'range'])[M].mean().round(3).to_dict('index').items()}
res['jump_rate'] = {f'{k[0]}|{k[1]}': round(v, 4) for k, v in jr.groupby(['range', 'system']).jump_rate.mean().to_dict().items()}
res['jump_rate_by_domain_ref'] = jr[jr.system == 'ref'].groupby(['range', 'domain']).jump_rate.mean().round(4).to_dict()
res['jump_rate_by_domain_ref'] = {f'{k[0]}|{k[1]}': v for k, v in res['jump_rate_by_domain_ref'].items()}

# Table 9 with CIs and tests (natural vs synthetic, wide = paper setting; and male range)
t9 = []
for key in ['wide', 'male']:
    ns = df[(df.cond == 'natural_vs_synthetic') & (df.range == key)]
    for dom, g in ns.groupby('domain'):
        for m in ['mcd_db', 'f0_raw', 'f0_meannorm', 'vuv_error']:
            pv = g.pivot_table(index='item', columns='b', values=m).dropna()
            fr = stats.friedmanchisquare(*[pv[s] for s in SYS])
            t9.append(dict(range=key, domain=dom, metric=m, friedman_chi2=round(float(fr.statistic), 2), df=3, p=float(fr.pvalue), n=len(pv),
                           **{s: ci(g[g.b == s][m]) for s in SYS}))
    for m in ['mcd_db', 'f0_raw', 'f0_meannorm', 'vuv_error']:
        for s in SYS:
            g = ns[ns.b == s]; kw = stats.kruskal(*[x[m].dropna() for _, x in g.groupby('domain')])
            t9.append(dict(range=key, domain='ALL(KW across domains)', metric=m, system=s, kw_H=round(float(kw.statistic), 2), df=3, p=float(kw.pvalue)))
pd.DataFrame(t9).to_csv(OUT + '/e5_table9_ci_tests.csv', index=False)
json.dump(res, open(OUT + '/f0_baselines.json', 'w'), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
