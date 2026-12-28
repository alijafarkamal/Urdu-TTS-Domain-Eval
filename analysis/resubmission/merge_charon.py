"""Build results_resub/: published per-file results with the 60 Gemini Emotional clips replaced by the Charon clips."""
import re, unicodedata, sys, pandas as pd, numpy as np, jiwer
B = '/mnt/project-files/tallip_revision/results_merged'; C = '/mnt/project-files/tallip_resubmission/charon'
O = '/mnt/project-files/tallip_resubmission/results_resub'; F = '/mnt/project-files/tallip_resubmission/f0_audit/f0_mcd_final_pairs.csv'
DIAC = re.compile('[ً-ٰٟۖ-ۭؐ-ؚ]')
MAP = str.maketrans({'ي': 'ی', 'ى': 'ی', 'ك': 'ک', 'ه': 'ہ', 'ۀ': 'ہ', 'ة': 'ہ', 'ۃ': 'ہ', 'أ': 'ا', 'إ': 'ا', 'آ': 'آ', 'ٱ': 'ا',
                     '۰': '0', '۱': '1', '۲': '2', '۳': '3', '۴': '4', '۵': '5', '۶': '6', '۷': '7', '۸': '8', '۹': '9',
                     '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4', '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9',
                     '‌': ' ', '‍': '', '‏': '', '‎': ''})
def norm(t):
    t = unicodedata.normalize('NFC', str(t)).translate(MAP); t = DIAC.sub('', t).lower()
    t = re.sub(r'[^\w\s]|_', ' ', t); return re.sub(r'\s+', ' ', t).strip()
num = pd.read_csv(f'{C}/charon_numeric.csv', dtype={'item': str}); num['item'] = 'emot_' + num['item']
txt = pd.read_csv(f'{C}/charon_text.psv', sep='|', dtype={'item': str}); txt['item'] = 'emot_' + txt['item']
N = num.set_index('item'); T = txt.set_index('item')
isG = lambda d: (d.system == 'gemini') & d['item'].astype(str).str.startswith('emot_')
# WER/CER
w = pd.read_csv(f'{B}/wer_cer_per_file.csv')
for idx in w[isG(w)].index:
    r = w.loc[idx]; hyp = T.loc[r['item'], 'whisper_hyp' if 'whisper' in r.asr else 'mms_hyp']; h = norm(hyp); ref = r.ref_text
    w.loc[idx, 'hyp'] = h; w.loc[idx, 'wer'] = jiwer.wer(ref, h) if h else 1.0
    w.loc[idx, 'cer'] = jiwer.cer(ref.replace(' ', ''), h.replace(' ', '')) if h else 1.0
chk = w[isG(w) & w.asr.str.contains('whisper')].set_index('item')
print('whisper recomputed vs laptop: max |dWER|', float((chk.wer - T.wer.reindex(chk.index)).abs().max()), 'max |dCER|', float((chk.cer - T.cer.reindex(chk.index)).abs().max()))
w.to_csv(f'{O}/wer_cer_per_file.csv', index=False)
a = pd.read_csv(f'{B}/asr_raw.csv')
for idx in a[a.file.str.startswith('audio/gemini/emot_')].index:
    it = a.loc[idx, 'file'].split('/')[-1][:-5]; a.loc[idx, 'hyp'] = T.loc[it, 'whisper_hyp' if 'whisper' in a.loc[idx, 'model'] else 'mms_hyp']
a.to_csv(f'{O}/asr_raw.csv', index=False)
u = pd.read_csv(f'{B}/utmos_per_file.csv')
m = u.file.str.startswith('audio/gemini/emot_'); u.loc[m, 'utmos'] = [T.loc[f.split('/')[-1][:-5], 'utmos'] for f in u.file[m]]; u.to_csv(f'{O}/utmos_per_file.csv', index=False)
s = pd.read_csv(f'{B}/speaker_sim_per_file.csv')
for c in ('ecapa_cos', 'resemblyzer_cos'): s.loc[isG(s), c] = s.loc[isG(s), 'item'].map(N[c]).values
s.to_csv(f'{O}/speaker_sim_per_file.csv', index=False)
mf = pd.read_csv(f'{B}/mcd_f0_per_file.csv'); g = isG(mf)
for c, k in (('mcd_db', 'mcd_db'), ('f0_rmse_cents_raw', 'h_wide_raw'), ('f0_rmse_cents_meannorm', 'h_wide_norm'), ('vuv_error', 'h_wide_vuv'), ('n_voiced', 'h_wide_n')):
    mf.loc[g, c] = mf.loc[g, 'item'].map(N[k]).values
mf.to_csv(f'{O}/mcd_f0_per_file.csv', index=False)
fp = pd.read_csv(F); g = (fp.cond == 'nat_syn') & isG(fp)
for f0 in ('h_wide', 'h_male', 'p_2pass'):
    gg = g & (fp.f0 == f0)
    for c in ('raw', 'norm', 'corr', 'vuv', 'n'): fp.loc[gg, c] = fp.loc[gg, 'item'].map(N[f'{f0}_{c}']).values
    fp.loc[gg, 'mcd'] = fp.loc[gg, 'item'].map(N['mcd_db']).values
gg = g & (fp.f0 == 'p_25'); fp = fp[~gg]  # no Charon value for the 2.5*q3 variant; drop those 60 rows
fp.to_csv(f'{O}/f0_pairs.csv', index=False)
for f in ('pairs.csv', 'regenerated_or_excluded.csv'):
    pd.read_csv(f'{B}/{f}').to_csv(f'{O}/{f}', index=False)
rg = pd.read_csv(f'{O}/regenerated_or_excluded.csv')
rg = pd.concat([rg, pd.DataFrame([dict(system='gemini', item=f'emot_{k:02d}', action='regenerated', reason='voice Charon and the standard instruction, as in the other domains', tries=1) for k in range(60)])])
rg.to_csv(f'{O}/regenerated_or_excluded.csv', index=False); print('done', len(rg))
