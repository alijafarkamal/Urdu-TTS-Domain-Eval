"""Text-side checks for the TALLIP editor's comments (no audio needed).
E2 Urdu error categories, E3 MMS recogniser bias, E4 WER spacing, E6 pairwise Wilcoxon with Holm,
E8 domain vs corpus/punctuation within the single UrduSpeech speaker."""
import sys, json, itertools, numpy as np, pandas as pd
from collections import Counter, defaultdict
from rapidfuzz.distance import Levenshtein
from scipy import stats

R = sys.argv[1]; OUT = sys.argv[2]
w = pd.read_csv(R + '/results/wer_cer_per_file.csv')
w['ref_text'] = w.ref_text.fillna(''); w['hyp'] = w.hyp.fillna('')
sent = pd.read_csv(R + '/data/sentences.csv')
ut = pd.read_csv(R + '/results/utmos_per_file.csv')
SYS = ['edgetts', 'gemini', 'mmstts', 'indic_parler', 'natural_reference']
res = {}

# ---------- E2: character error categories ----------
CAT = {
    'aspirate_h (ھ)': set('ھ'),
    'retroflex (ٹ ڈ ڑ)': set('ٹڈڑ'),
    'nasal (ں)': set('ں'),
    'Perso-Arabic cons. (ق خ غ ز ذ ض ظ ث ص ط ع ح ژ ف)': set('قخغزذضظثصطعحژف'),
    'long vowel letters (ا آ و ی ے)': set('اآویے'),
    'other letters': None,
}
def cat_of(c):
    for k, s in CAT.items():
        if s and c in s: return k
    return 'other letters'
MERGERS = {('ق', 'ک'): 'q->k', ('خ', 'ک'): 'x->k(h)', ('غ', 'گ'): 'gh->g', ('ز', 'ج'): 'z->j', ('ذ', 'ج'): 'z->j',
           ('ض', 'ج'): 'z->j', ('ظ', 'ج'): 'z->j', ('ف', 'پ'): 'f->p(h)', ('ٹ', 'ت'): 'retroflex->dental', ('ڈ', 'د'): 'retroflex->dental',
           ('ڑ', 'ر'): 'retroflex->dental', ('ت', 'ٹ'): 'dental->retroflex', ('د', 'ڈ'): 'dental->retroflex', ('ں', 'ن'): 'nasal->n',
           ('ن', 'ں'): 'n->nasal', ('ھ', 'ہ'): 'aspirate->h', ('ہ', 'ھ'): 'h->aspirate'}
rows = []; merg = defaultdict(Counter); ins_share = {}
for (asr, sysn), g in w.groupby(['asr', 'system']):
    tot = Counter(); err = Counter(); ins = 0; nerr = 0
    for r, h in zip(g.ref_text, g.hyp):
        r2, h2 = r.replace(' ', ''), h.replace(' ', '')
        for c in r2: tot[cat_of(c)] += 1
        for op in Levenshtein.editops(r2, h2):
            if op.tag == 'insert': ins += 1; nerr += 1; continue
            nerr += 1
            rc = r2[op.src_pos]; err[cat_of(rc)] += 1
            if op.tag == 'replace':
                k = MERGERS.get((rc, h2[op.dest_pos]))
                if k: merg[(asr, sysn)][k] += 1
    for k in CAT: rows.append(dict(asr=asr, system=sysn, category=k, ref_chars=tot[k], errors=err[k], rate=err[k] / max(tot[k], 1)))
    ins_share[f'{asr}|{sysn}'] = ins / max(nerr, 1)
cat = pd.DataFrame(rows)
piv = cat.pivot_table(index=['asr', 'category'], columns='system', values='rate')[SYS]
res['E2_category_error_rate'] = piv.round(4).reset_index().to_dict('records')
res['E2_insertion_share'] = {k: round(v, 3) for k, v in ins_share.items()}
res['E2_merger_counts'] = {f'{a}|{s}': dict(c) for (a, s), c in merg.items()}
cat.to_csv(OUT + '/e2_error_categories.csv', index=False)

# word-level examples (Whisper) for the write-up
ex = []
wh = w[w.asr == 'whisper-large-v3']
for sysn in SYS:
    g = wh[wh.system == sysn].sort_values('cer')
    for r in g.itertuples():
        rt, ht = r.ref_text.split(), r.hyp.split()
        for op in Levenshtein.opcodes(rt, ht):
            if op.tag == 'replace' and op.src_end - op.src_start == 1 and op.dest_end - op.dest_start == 1:
                a, b = rt[op.src_start], ht[op.dest_start]
                ops = [(x.tag, a[x.src_pos] if x.tag != 'insert' else '', b[x.dest_pos] if x.tag != 'delete' else '') for x in Levenshtein.editops(a, b)]
                ex.append(dict(system=sysn, item=r.item, domain=r.domain, ref_word=a, hyp_word=b, char_ops=json.dumps(ops, ensure_ascii=False),
                               merger=';'.join(MERGERS.get((o[1], o[2]), '') for o in ops if o[0] == 'replace' and MERGERS.get((o[1], o[2])))))
pd.DataFrame(ex).to_csv(OUT + '/e2_word_substitutions_whisper.csv', index=False)

# ---------- E3: does MMS-ASR favour MMS-TTS? ----------
m = w.groupby(['asr', 'system']).cer.mean().unstack(0)
m['ratio_to_natural_whisper'] = m['whisper-large-v3'] / m.loc['natural_reference', 'whisper-large-v3']
m['ratio_to_natural_mms'] = m['mms-1b-all'] / m.loc['natural_reference', 'mms-1b-all']
m['rank_whisper'] = m['whisper-large-v3'].rank(); m['rank_mms'] = m['mms-1b-all'].rank()
res['E3_cer_by_recogniser'] = m.round(4).reset_index().to_dict('records')
# paired test: MMS-TTS minus Edge CER difference under each recogniser
d = w[w.system.isin(['mmstts', 'edgetts'])].pivot_table(index=['item', 'asr'], columns='system', values='cer').dropna()
d['diff'] = d.mmstts - d.edgetts
dd = d['diff'].unstack('asr').dropna()
t = stats.wilcoxon(dd['whisper-large-v3'], dd['mms-1b-all'])
res['E3_gap_mms_minus_edge'] = dict(whisper=float(dd['whisper-large-v3'].mean()), mms=float(dd['mms-1b-all'].mean()), wilcoxon_W=float(t.statistic), p=float(t.pvalue), n=len(dd))

# ---------- E4: WER and spacing ----------
def wer_merge(r, h, K=3):
    """Word errors where a run of up to K ref words equal (spaces removed) to a run of up to K hyp words counts as correct."""
    R_, H_ = r.split(), h.split(); n, mlen = len(R_), len(H_)
    D = np.full((n + 1, mlen + 1), 1e9); D[0, :] = np.arange(mlen + 1); D[:, 0] = np.arange(n + 1)
    for i in range(1, n + 1):
        for j in range(1, mlen + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (R_[i - 1] != H_[j - 1]))
            for a in range(1, K + 1):
                for b in range(1, K + 1):
                    if (a > 1 or b > 1) and i - a >= 0 and j - b >= 0 and ''.join(R_[i - a:i]) == ''.join(H_[j - b:j]):
                        D[i, j] = min(D[i, j], D[i - a, j - b])
    return D[n, mlen] / max(n, 1)
w['wer_spacefree'] = [wer_merge(r, h) for r, h in zip(w.ref_text, w.hyp)]
w['cer_nospace'] = [Levenshtein.distance(r.replace(' ', ''), h.replace(' ', '')) / max(len(r.replace(' ', '')), 1) for r, h in zip(w.ref_text, w.hyp)]
e4 = w.groupby(['asr', 'domain', 'system'])[['wer', 'wer_spacefree', 'cer', 'cer_nospace']].mean().round(4)
e4.to_csv(OUT + '/e4_wer_spacing.csv')
res['E4_overall'] = w.groupby(['asr', 'system'])[['wer', 'wer_spacefree', 'cer', 'cer_nospace']].mean().round(4).reset_index().to_dict('records')
res['E4_share_spacing_only_errors'] = w.groupby(['asr', 'system']).apply(lambda g: float(((g.wer - g.wer_spacefree).sum()) / max(g.wer.sum(), 1e-9))).round(3).to_dict()
res['E4_share_spacing_only_errors'] = {f'{k[0]}|{k[1]}': v for k, v in res['E4_share_spacing_only_errors'].items()}

# ---------- E6: pairwise Wilcoxon, Holm-adjusted, per domain (Whisper CER and UTMOS) ----------
def holm(ps):
    o = np.argsort(ps); m_ = len(ps); adj = np.empty(m_); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m_ - k) * ps[i])); adj[i] = run
    return adj
ut['system'] = ut.file.str.split('/').str[1]; ut['item'] = ut.file.str.split('/').str[2].str.replace('.flac', '')
ut['system'] = ut.system.replace({'ref': 'natural_reference'})
ut = ut.merge(sent[['item', 'domain']], on='item')
tabs = []
for metric, df in [('whisper_cer', wh.rename(columns={'cer': 'v'})), ('utmos', ut.rename(columns={'utmos': 'v'}))]:
    for dom, g in df.groupby('domain'):
        pv = g.pivot_table(index='item', columns='system', values='v')
        pairs = list(itertools.combinations(SYS[:4], 2)); out = []
        for a, b in pairs:
            x = pv[[a, b]].dropna(); s = stats.wilcoxon(x[a], x[b])
            r_rb = 1 - 2 * s.statistic / (len(x) * (len(x) + 1) / 2)  # matched-pairs rank-biserial (magnitude)
            out.append(dict(metric=metric, domain=dom, a=a, b=b, n=len(x), median_diff=float((x[a] - x[b]).median()), W=float(s.statistic), p=float(s.pvalue), rank_biserial=abs(r_rb)))
        adj = holm(np.array([o['p'] for o in out]))
        for o, p in zip(out, adj): o['p_holm'] = float(p)
        tabs += out
pd.DataFrame(tabs).to_csv(OUT + '/e6_pairwise_wilcoxon_holm.csv', index=False)

# ---------- E8: domain vs corpus and punctuation, single UrduSpeech speaker ----------
sent['final_punct'] = sent.text.astype(str).str.strip().str[-1].isin(list('۔.?!؟'))
wh2 = wh.merge(sent[['item', 'source_corpus', 'final_punct']], on='item')
us = wh2[wh2.source_corpus.str.startswith('UrduSpeech')]
e8 = {}
for s_ in SYS:
    g = us[us.system == s_]
    groups = [x.cer.values for _, x in g.groupby('source_corpus')]
    h = stats.kruskal(*groups)
    e8[s_] = dict(means={k: round(float(v), 4) for k, v in g.groupby('source_corpus').cer.mean().items()}, H=round(float(h.statistic), 2), df=len(groups) - 1, p=float(h.pvalue))
res['E8_whisper_cer_within_UrduSpeech_speaker'] = e8
res['E8_punct_by_corpus'] = sent.groupby('source_corpus').final_punct.agg(['sum', 'count']).to_dict('index')
# Indic punctuation effect inside UrduSpeech only, where both exist?
ip = us[us.system == 'indic_parler']
res['E8_indic_cer_by_punct_within_UrduSpeech'] = ip.groupby(['source_corpus', 'final_punct']).cer.agg(['mean', 'count']).round(4).reset_index().to_dict('records')
ut2 = ut.merge(sent[['item', 'source_corpus']], on='item')
res['E8_utmos_by_corpus'] = ut2.groupby(['source_corpus', 'system']).utmos.mean().unstack().round(3).to_dict('index')

json.dump(res, open(OUT + '/text_checks.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(res, ensure_ascii=False, indent=1, default=str)[:12000])
