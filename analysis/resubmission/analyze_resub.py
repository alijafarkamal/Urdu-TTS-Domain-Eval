"""Aggregate Kaggle outputs into LaTeX tables + a JSON of key numbers.
Usage: python analyze.py <results_out_dir> <manuscript_dir>
"""
import sys, json, os, itertools
import numpy as np, pandas as pd
from scipy import stats

R, M = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
SYS = ['edgetts', 'gemini', 'indic_parler', 'mmstts']
SN = {'edgetts': 'Edge', 'gemini': 'Gemini', 'indic_parler': 'Indic Parler', 'mmstts': 'MMS', 'natural_reference': 'Natural ref.'}
DOM = ['Formal', 'Conversational', 'Literary_storytelling', 'Emotional']
DN = {'Formal': 'Formal', 'Conversational': 'Conversational', 'Literary_storytelling': 'Literary', 'Emotional': 'Emotional'}
K = {}

def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0: return np.nan, np.nan, np.nan
    b = rng.choice(x, (10000, len(x))).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

def fmt_p(p):
    return '$p<0.001$' if p < 0.001 else f'$p={p:.3f}$'

def friedman(df, val):
    """Friedman across systems within each domain on matched items; Holm-corrected Wilcoxon post hoc."""
    out = {}
    for d in DOM:
        w = df[df.domain == d].pivot_table(index='item', columns='system', values=val).reindex(columns=SYS).dropna()
        if len(w) < 5: continue
        chi, p = stats.friedmanchisquare(*[w[s] for s in SYS])
        pairs = []
        for a, b in itertools.combinations(SYS, 2):
            try: res = stats.wilcoxon(w[a], w[b]); pairs.append((a, b, res.pvalue, (w[a] - w[b]).median(), float(res.statistic)))
            except ValueError: pairs.append((a, b, 1.0, 0.0, float('nan')))
        ps = np.array([x[2] for x in pairs]); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
        for r, i in enumerate(order):
            run = max(run, min(1, ps[i] * (len(ps) - r))); adj[i] = run
        out[d] = dict(chi2=chi, p=p, n=len(w), post=[(a, b, float(q), float(md), W) for (a, b, _, md, W), q in zip(pairs, adj)])
    return out

def kruskal(df, val):
    out = {}
    for s in SYS:
        g = [df[(df.system == s) & (df.domain == d)][val].dropna() for d in DOM]
        if min(len(x) for x in g) < 5: continue
        H, p = stats.kruskal(*g); out[s] = dict(H=H, p=p)
    return out

def table(df, val, caption, label, digits=2, natural=None, lower_better=True):
    rows = []
    cols = SYS + (['natural_reference'] if natural is not None else [])
    head = 'Domain & ' + ' & '.join(SN[c] for c in cols) + r' \\'
    for d in DOM:
        cells = []; means = {}
        for c in cols:
            src = natural if c == 'natural_reference' else df
            x = src[(src.domain == d) & (src.system == c)][val]
            m, lo, hi = ci(x); means[c] = m
            cells.append((m, lo, hi))
        best = (min if lower_better else max)([means[s] for s in SYS])
        txt = []
        for c, (m, lo, hi) in zip(cols, cells):
            s = f'{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]' if not np.isnan(m) else '--'
            if c in SYS and m == best: s = r'\textbf{' + s + '}'
            txt.append(s)
        rows.append(DN[d] + ' & ' + ' & '.join(txt) + r' \\')
    # overall (pooled over 240 matched items)
    txt = []
    for c in cols:
        src = natural if c == 'natural_reference' else df
        m, lo, hi = ci(src[src.system == c][val]); txt.append(f'{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]')
    rows.append(r'\midrule All (240) & ' + ' & '.join(txt) + r' \\')
    return ('\\begin{table}[t]\n\\caption{' + caption + '}\\label{' + label + '}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n'
            '\\begin{tabular}{@{}l' + 'c' * len(cols) + '@{}}\n\\toprule\n' + head + '\n\\midrule\n' + '\n'.join(rows) +
            '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')

def stat_text(name, fr, kw):
    t = [f'\\paragraph{{Tests for {name}.}} Friedman tests across systems: ']
    t.append('; '.join(f'{DN[d]} $\\chi^2(3)={v["chi2"]:.2f}$, {fmt_p(v["p"])} ($n={v["n"]}$)' for d, v in fr.items()))
    t.append('. Kruskal--Wallis tests across domains: ')
    t.append('; '.join(f'{SN[s]} $H(3)={v["H"]:.2f}$, {fmt_p(v["p"])}' for s, v in kw.items()))
    t.append('.\n')
    return ''.join(t)

out = []
pairs = pd.read_csv(f'{R}/pairs.csv').fillna('')
K['n_pairs'] = len(pairs)

# ---------- WER / CER ----------
if os.path.exists(f'{R}/wer_cer_per_file.csv'):
    w = pd.read_csv(f'{R}/wer_cer_per_file.csv').fillna('')
    for asr in w.asr.unique():
        a = w[w.asr == asr]; syn = a[a.system != 'natural_reference']; nat = a[a.system == 'natural_reference']
        tag = 'whisper' if 'whisper' in asr else 'mms'
        for val in ['cer', 'wer']:
            K[f'{tag}_{val}'] = {f'{d}|{s}': float(syn[(syn.domain == d) & (syn.system == s)][val].mean()) for d in DOM for s in SYS}
            K[f'{tag}_{val}_nat'] = {d: float(nat[nat.domain == d][val].mean()) for d in DOM}
            K[f'{tag}_{val}_overall'] = {s: float(syn[syn.system == s][val].mean()) for s in SYS + []}
            K[f'{tag}_{val}_nat_overall'] = float(nat[val].mean())
        out.append(table(syn, 'cer', f'Character error rate (CER, \\%) of {asr} on synthetic speech and on the natural reference recordings of the same sentences (mean and 95\\% bootstrap CI; $n=60$ sentences per cell, 240 overall). Lower is better; bold marks the lowest system per domain.'.replace('\\%)', ')'), f'tab:cer_{tag}', 3, nat))
        out.append(table(syn, 'wer', f'Word error rate (WER) of {asr}, as in \\Cref{{tab:cer_{tag}}}.', f'tab:wer_{tag}', 3, nat))
        fr = friedman(syn, 'cer'); kw = kruskal(syn, 'cer')
        out.append(stat_text(f'CER ({asr})', fr, kw)); K[f'{tag}_cer_tests'] = dict(friedman=fr, kruskal=kw)
    # reference sanity: sentences where the recogniser fails badly on natural speech
    nat = w[(w.system == 'natural_reference') & (w.asr.str.contains('whisper'))]
    K['ref_cer_gt_50pct'] = int((nat.cer > 0.5).sum()); K['ref_items'] = int(len(nat))
    K['ref_bad_items'] = nat[nat.cer > 0.5][['domain', 'item', 'cer']].to_dict('records')

# ---------- UTMOS ----------
if os.path.exists(f'{R}/utmos_per_file.csv'):
    u = pd.read_csv(f'{R}/utmos_per_file.csv')
    U = dict(zip(u.file, u.utmos))
    syn = pairs.assign(utmos=pairs.syn.map(U))
    nat = pairs.drop_duplicates('item').assign(system='natural_reference', utmos=lambda d: d.ref.map(U))
    out.append(table(syn, 'utmos', 'Predicted MOS (UTMOS strong learner, 1--5) for synthetic and natural speech (mean and 95\\% bootstrap CI). Higher is better. UTMOS was trained on English ratings and is used here as an indicator of signal quality, not as a validated estimate of Urdu listeners\' judgements.', 'tab:utmos', 2, nat, lower_better=False))
    fr = friedman(syn, 'utmos'); kw = kruskal(syn, 'utmos'); out.append(stat_text('UTMOS', fr, kw))
    K['utmos'] = {f'{d}|{s}': float(syn[(syn.domain == d) & (syn.system == s)].utmos.mean()) for d in DOM for s in SYS}
    K['utmos_nat'] = {d: float(nat[nat.domain == d].utmos.mean()) for d in DOM}
    K['utmos_overall'] = {s: float(syn[syn.system == s].utmos.mean()) for s in SYS}
    K['utmos_tests'] = dict(friedman=fr, kruskal=kw)

# ---------- speaker similarity + Urdu verification check ----------
if os.path.exists(f'{R}/speaker_sim_per_file.csv'):
    sp = pd.read_csv(f'{R}/speaker_sim_per_file.csv')
    for enc, col in [('ECAPA-TDNN', 'ecapa_cos'), ('Resemblyzer', 'resemblyzer_cos')]:
        out.append(table(sp, col, f'Cosine similarity between {enc} embeddings of each synthetic utterance and its natural reference (mean and 95\\% bootstrap CI). No system was asked to imitate the reference speaker, so this describes how close each fixed voice is to each corpus voice; it is not a quality ranking.', f'tab:spk_{col}', 3, None, lower_better=False))
        K[col] = {f'{d}|{s}': float(sp[(sp.domain == d) & (sp.system == s)][col].mean()) for d in DOM for s in SYS}
    if os.path.exists(f'{R}/embeddings.npz'):
        z = np.load(f'{R}/embeddings.npz', allow_pickle=True); files = list(z['files'])
        refs = pairs.drop_duplicates('item')
        corpus = {r.ref: ('urduspeech' if (r.domain in ['Conversational', 'Literary_storytelling'] or r.subset == 'wiki') else ('fleurs' if r.subset == 'fleurs' else 'urduser')) for r in refs.itertuples()}
        idx = {f: i for i, f in enumerate(files)}
        us = [f for f, c in corpus.items() if c == 'urduspeech' and f in idx]; other = [f for f, c in corpus.items() if c != 'urduspeech' and f in idx]
        eer = {}
        for enc in ['ecapa', 'resemblyzer']:
            E = z[enc] / np.linalg.norm(z[enc], axis=1, keepdims=True)
            same = [E[idx[a]] @ E[idx[b]] for a, b in itertools.combinations(us, 2)]
            diff = [E[idx[a]] @ E[idx[b]] for a in us for b in other]
            sc = np.r_[same, diff]; lab = np.r_[np.ones(len(same)), np.zeros(len(diff))]
            th = np.unique(sc); fr_ = np.array([(np.array(same) < t).mean() for t in th]); fa = np.array([(np.array(diff) >= t).mean() for t in th])
            i = np.argmin(abs(fr_ - fa)); eer[enc] = float((fr_[i] + fa[i]) / 2)
            K[f'eer_{enc}'] = eer[enc]; K[f'same_mean_{enc}'] = float(np.mean(same)); K[f'diff_mean_{enc}'] = float(np.mean(diff))
        K['eer_pairs'] = dict(same=len(us) * (len(us) - 1) // 2, diff=len(us) * len(other))

# ---------- MCD / F0 (Praat two-pass; Harvest values go to the appendix) ----------
if os.path.exists(f'{R}/f0_pairs.csv'):
    fp = pd.read_csv(f'{R}/f0_pairs.csv')
    ns = fp[(fp.cond == 'nat_syn') & (fp.f0 == 'p_2pass')].rename(columns={'mcd': 'mcd_db', 'corr': 'f0_corr', 'norm': 'f0_norm', 'vuv': 'vuv_error'})
    ns = ns.merge(pairs[['item', 'system', 'domain']].drop_duplicates(), on=['item', 'system'], suffixes=('_x', ''))
    rows = []
    def cell(x, v, dg):
        m, lo, hi = ci(x[v]); return f'{m:.{dg}f} [{lo:.{dg}f}, {hi:.{dg}f}]'
    for v, nm, dg in (('mcd_db', 'MCD (dB)', 2), ('f0_corr', 'F0 correlation', 2), ('f0_norm', 'F0 RMSE (cents)', 0), ('vuv_error', 'Voicing error', 2)):
        rows.append(r'\multicolumn{5}{@{}l}{\textit{' + nm + r'}} \\')
        for d in DOM + ['All']:
            x = ns if d == 'All' else ns[ns.domain == d]
            rows.append(('\\quad ' + ('All (240)' if d == 'All' else DN[d])) + ' & ' + ' & '.join(cell(x[x.system == s], v, dg) for s in SYS) + r' \\')
    nn = fp[(fp.cond == 'nat_nat_male') & (fp.f0 == 'p_2pass')]
    K['baseline_male_male'] = {v: float(nn[c].mean()) for v, c in (('mcd_db', 'mcd'), ('f0_corr', 'corr'), ('f0_norm', 'norm'), ('vuv', 'vuv'))}
    ws = fp[(fp.cond == 'wrong_sentence') & (fp.f0 == 'p_2pass')]
    K['baseline_wrong_sentence'] = {v: float(ws[c].mean()) for v, c in (('mcd_db', 'mcd'), ('f0_corr', 'corr'), ('f0_norm', 'norm'))}
    b = K['baseline_male_male']; w_ = K['baseline_wrong_sentence']
    cap = (f'Reference-based distances to the natural recording (mean and 95\\% bootstrap CI over sentences): MCD, Pearson correlation of the log-F0 contours (higher is closer), mean-normalised F0 RMSE in cents and voicing decision error, with F0 from two-pass Praat. '
           f'Reference values: two male FLEURS speakers reading the same sentence (100 pairs) give MCD {b["mcd_db"]:.2f}\\,dB, F0 correlation {b["f0_corr"]:.2f} and F0 RMSE {b["f0_norm"]:.0f} cents; a synthetic clip against the recording of another sentence gives {w_["mcd_db"]:.2f}\\,dB, {w_["f0_corr"]:.2f} and {w_["f0_norm"]:.0f} cents. '
           'Synthetic and reference voices are different speakers.')
    out.append('\\begin{table}[t]\n\\caption{' + cap + '}\\label{tab:mcdf0}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & ' + ' & '.join(SN[s] for s in SYS) + r' \\' + '\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    for v in ['mcd_db', 'f0_corr', 'f0_norm', 'vuv_error']:
        K[v] = {f'{d}|{s}': float(ns[(ns.domain == d) & (ns.system == s)][v].mean()) for d in DOM for s in SYS}
        K[v + '_overall'] = {s: float(ns[ns.system == s][v].mean()) for s in SYS}
        K[v + '_tests'] = dict(friedman=friedman(ns, v), kruskal=kruskal(ns, v))
        out.append(stat_text({'mcd_db': 'MCD', 'f0_corr': 'F0 correlation', 'f0_norm': 'F0 RMSE', 'vuv_error': 'voicing error'}[v], K[v + '_tests']['friedman'], K[v + '_tests']['kruskal']))

open(f'{M}/results_tables_generated.tex', 'w').write('\n'.join(out))
json.dump(K, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'key_numbers.json'), 'w'), indent=1, default=float)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'posthoc.json'), 'w').write(json.dumps({k: v for k, v in K.items() if k.endswith('_tests')}, indent=1, default=float))
print(json.dumps({k: v for k, v in K.items() if 'tests' not in k and 'bad_items' not in k}, indent=1, default=float)[:6000])
