"""Supplementary analyses reported in the paper (punctuation effect, UTMOS by source, per-emotion F0, 12-cell listener agreement).
Usage: python supplementary_checks.py <results_merged_dir> <key_numbers.json>
"""
import sys, json
import numpy as np, pandas as pd
from scipy import stats
R, KN = sys.argv[1], sys.argv[2]
K = json.load(open(KN))
SYS = ['edgetts', 'gemini', 'indic_parler', 'mmstts']
DOM = ['Formal', 'Conversational', 'Literary_storytelling', 'Emotional']
pairs = pd.read_csv(f'{R}/pairs.csv')
wc = pd.read_csv(f'{R}/wer_cer_per_file.csv')
ut = pd.read_csv(f'{R}/utmos_per_file.csv')
mf = pd.read_csv(f'{R}/mcd_f0_per_file.csv')
out = {}
# 1. listener agreement without the Emotional domain
L = {('Conversational','edgetts'):3.093,('Literary_storytelling','edgetts'):3.361,('Formal','edgetts'):3.373,('Emotional','edgetts'):1.963,
     ('Conversational','gemini'):3.148,('Literary_storytelling','gemini'):3.602,('Formal','gemini'):3.244,('Emotional','gemini'):2.167,
     ('Conversational','indic_parler'):2.148,('Literary_storytelling','indic_parler'):2.214,('Formal','indic_parler'):2.738,('Emotional','indic_parler'):1.296,
     ('Conversational','mmstts'):2.556,('Literary_storytelling','mmstts'):2.631,('Formal','mmstts'):2.619,('Emotional','mmstts'):1.481}
for key in ['utmos','whisper_cer','mms_cer','ecapa_cos','mcd_db']:
    if key not in K: continue
    c=[(L[(d,s)],K[key][f'{d}|{s}']) for d in DOM[:3] for s in SYS]
    r,p=stats.spearmanr([a for a,_ in c],[b for _,b in c]); out[f'agree12_{key}']=(round(r,2),round(p,3))
# 2. final punctuation and Indic Parler-TTS
txt = pairs.drop_duplicates('item').set_index('item')['text']
punct = txt.str.strip().str[-1].isin(list('۔؟!.?'))
w = wc[wc.asr.str.contains('whisper')].copy(); w['punct']=w['item'].map(punct)
out['n_punct'] = int(punct.sum()); out['n_nopunct'] = int((~punct).sum())
for s in SYS:
    ws=w[w.system==s]; out[f'cer_{s}_punct/nopunct']=(round(ws[ws.punct].cer.mean(),3),round(ws[~ws.punct].cer.mean(),3))
ip=w[w.system=='indic_parler'].copy()
ip['longer']=ip.hyp.fillna('').str.replace(' ','').str.len() > 1.05*ip.ref_text.str.replace(' ','').str.len()
out['indic_longer_punct/nopunct']=(round(ip[ip.punct].longer.mean(),2),round(ip[~ip.punct].longer.mean(),2))
# 3. UTMOS by source within Formal
ut['system']=ut.file.str.split('/').str[1]; ut['item']=ut.file.str.split('/').str[-1].str.replace('.flac','',regex=False)
sub=pairs.drop_duplicates('item').set_index('item')['subset']; dom=pairs.drop_duplicates('item').set_index('item')['domain']
ut['subset']=ut['item'].map(sub); ut['domain']=ut['item'].map(dom)
f=ut[ut.domain=='Formal']
out['formal_utmos_by_subset']=f.groupby(['system','subset']).utmos.mean().round(2).to_dict()
# 4. per-emotion F0 (mean-normalised) in Emotional
e=mf[mf.domain=='Emotional']
out['f0_by_emotion']=e.groupby(['emotion','system']).f0_rmse_cents_meannorm.mean().round(0).unstack().to_dict()
out['min_f0_meannorm_cell']=round(mf.groupby(['domain','system']).f0_rmse_cents_meannorm.mean().min(),0)
# 5. reference UTMOS vs F0 error (Emotional)
ref=ut[ut.system=='ref'].set_index('item').utmos
for s in SYS:
    es=e[e.system==s].copy(); es['ru']=es['item'].map(ref)
    r,p=stats.spearmanr(es.ru,es.f0_rmse_cents_meannorm,nan_policy='omit'); out[f'refutmos_f0_{s}']=(round(r,2),round(p,4))
for k,v in out.items(): print(k, v)
