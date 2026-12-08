import pandas as pd, numpy as np
import sys
# Usage: python merge.py MAIN_OUT_DIR INDIC_OUT_DIR MERGED_DIR
# Combines the main and Indic-Parler Kaggle runs; the 91 natural references scored in both runs are kept once.
A,B,O=sys.argv[1],sys.argv[2],sys.argv[3]
keys={'pairs':['domain','item','system'],'wer_cer_per_file':['asr','domain','item','system'],
'utmos_per_file':['file'],'speaker_sim_per_file':['domain','item','system'],'mcd_f0_per_file':['domain','item','system'],
'asr_raw':None,'regenerated_or_excluded':None}
for f,k in keys.items():
    a=pd.read_csv(f'{A}/{f}.csv');b=pd.read_csv(f'{B}/{f}.csv');m=pd.concat([a,b])
    n=len(m)
    m=m.drop_duplicates(subset=k) if k else m.drop_duplicates()
    m.to_csv(f'{O}/{f}.csv',index=False);print(f,len(a),len(b),'->',len(m),'dropped',n-len(m))
za=np.load(f'{A}/embeddings.npz',allow_pickle=True);zb=np.load(f'{B}/embeddings.npz',allow_pickle=True)
files=list(za['files']);E=[za['ecapa']];R=[za['resemblyzer']];keep=[i for i,x in enumerate(zb['files']) if x not in set(files)]
files+= [zb['files'][i] for i in keep];E.append(zb['ecapa'][keep]);R.append(zb['resemblyzer'][keep])
np.savez(f'{O}/embeddings.npz',files=np.array(files),ecapa=np.vstack(E),resemblyzer=np.vstack(R));print('emb',len(files))
