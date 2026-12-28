"""Build appendix tables (app:extra) for the resubmission from results_resub and experiments_final."""
import json, sys, pandas as pd, numpy as np
R=sys.argv[1]; X=sys.argv[2]; A=sys.argv[3]; OUT=sys.argv[4]
SYS=['edgetts','gemini','indic_parler','mmstts']; NM={'edgetts':'Edge','gemini':'Gemini','indic_parler':'Indic Parler','mmstts':'MMS-TTS'}
DOM=['Formal','Conversational','Literary_storytelling','Emotional']; DN={'Literary_storytelling':'Literary'}
o=[]
# F0 by tracker
f=pd.read_csv(f'{R}/f0_pairs.csv'); trk=[('h_wide','Harvest 50--800\\,Hz'),('h_male','Harvest 65--300\\,Hz'),('p_2pass','Praat two-pass')]
o.append(r"""\begin{table}[h]
\caption{F0 correlation and mean-normalised F0 RMSE (cents) with three pitch extraction settings. ``Same contour'' compares a clip with a copy of itself shifted by five semitones and stretched unevenly in time (ideal values 1 and 0). Two-pass Praat (60--600\,Hz, then $0.75\,q_1$ to $1.5\,q_3$ of the first pass) is used in the main text.}\label{tab:f0trackers}
\small\begin{tabular}{@{}l"""+"cc"*3+r"""@{}}
\toprule
 & \multicolumn{2}{c}{"""+r"""} & \multicolumn{2}{c}{""".join(t for _,t in trk)+r"""} \\
Comparison & corr & RMSE & corr & RMSE & corr & RMSE \\
\midrule""")
def row(lab,d):
    v=[]
    for k,_ in trk:
        s=d[d.f0==k]; v+= [f"{s['corr'].mean():.2f}", f"{s['norm'].mean():.0f}"]
    o.append(lab+' & '+' & '.join(v)+r' \\')
row('Same contour (10 clips)',f[f.cond=='sanity_same_contour'])
row('Two male speakers, same sentence (100)',f[f.cond=='nat_nat_male'])
row('Two male speakers, other sentence (100)',f[f.cond=='nat_nat_male_wrong'])
o.append(r'\midrule')
ns=f[f.cond=='nat_syn']
for s in SYS: row(NM[s]+' vs natural (240)',ns[ns.system==s])
ws=f[f.cond=='wrong_sentence']
row('Synthetic vs other sentence (960)',ws)
o.append(r"""\bottomrule\end{tabular}\end{table}""")
# spacing
sp=pd.read_csv(f'{X}/e4_wer_spacing.csv')
o.append(r"""\begin{table}[h]
\caption{Word error rate as computed and space-free WER, over all 240 sentences. Space-free WER counts a run of up to three input words as correct when it equals a run of up to three recognised words once spaces are removed, so the difference between the two rows is due to word spacing alone.}\label{tab:spacing}
\small\begin{tabular}{@{}llccccc@{}}
\toprule
Recogniser & & """+' & '.join(NM[s] for s in SYS)+r""" & Natural \\
\midrule""")
for asr,an in [('whisper-large-v3','Whisper large-v3'),('mms-1b-all','MMS-1B-all')]:
    d=sp[sp.asr==asr]
    for col,lab in [('wer','WER'),('wer_spacefree','space-free WER')]:
        vals=[]
        for s in SYS+['natural_reference']:
            x=d[d.system==s]
            vals.append(f"{x[col].mean():.3f}" if len(x) else '--')
        o.append(f"{an if col=='wer' else ''} & {lab} & "+' & '.join(vals)+r' \\')
o.append(r"""\bottomrule\end{tabular}\end{table}""")
# pairwise
P=json.load(open(f'{A}/posthoc.json'))
mets=[('whisper_cer_tests','Whisper CER'),('mms_cer_tests','MMS-1B-all CER'),('utmos_tests','UTMOS'),('mcd_db_tests','MCD'),('f0_corr_tests','F0 corr.'),('f0_norm_tests','F0 RMSE'),('vuv_error_tests','Voicing err.')]
for gi,grp in enumerate([mets[:4],mets[4:]]):
    o.append(r"""\begin{table}[h]
\caption{Pairwise Wilcoxon signed-rank tests between systems within each domain: statistic $W$ and Holm-adjusted $p$ (six comparisons per domain and measure). """+("Intelligibility, predicted quality and MCD. Friedman test results are given in the main text." if gi==0 else "F0 measures and voicing error.")+r"""}\label{tab:pairs-"""+("a" if gi==0 else "b")+"}"+r"""
\scriptsize\begin{tabular}{@{}ll"""+'rr'*len(grp)+r"""@{}}
\toprule
Domain & Pair & """+' & '.join(r'\multicolumn{2}{c}{'+l+'}' for _,l in grp)+r""" \\
 & & """+' & '.join(['$W$ & $p$']*len(grp))+r""" \\
\midrule""")
    for dom in DOM:
        first=True
        for i,a in enumerate(SYS):
            for b in SYS[i+1:]:
                cells=[]
                for k,_ in grp:
                    post=P[k]['friedman'][dom]['post']
                    m=[q for q in post if {q[0],q[1]}=={a,b}][0]
                    p=m[2]; cells+= [f"{m[4]:.0f}", ('$<$0.001' if p<0.001 else f"{p:.3f}")]
                o.append(f"{DN.get(dom,dom) if first else ''} & {NM[a]}--{NM[b]} & "+' & '.join(cells)+r' \\'); first=False
        if dom!=DOM[-1]: o.append(r'\addlinespace')
    o.append(r"""\bottomrule\end{tabular}\end{table}""")
open(OUT,'w').write('\n'.join(o)+'\n'); print('wrote',OUT)
