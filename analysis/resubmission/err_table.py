import pandas as pd, json, sys
d = pd.read_csv('/mnt/project-files/tallip_resubmission/experiments/e2_word_substitutions_whisper.csv')
RETRO = {('ٹ','ت'),('ڈ','د'),('ڑ','ر'),('ت','ٹ'),('د','ڈ'),('ر','ڑ')}
PA = {('ق','ک'),('غ','گ'),('خ','ک'),('ز','ج'),('ذ','ج'),('ض','ج'),('ظ','ج'),('ف','پ')}
HOMO = [set('زذضظ'), set('سصث'), set('تط'), set('حہھ'), set('اع'), set('یےئ'), set('ؤو'), set('آا')]
def homo(a,b): return any(a in g and b in g for g in HOMO)
def cat(r):
    ref, hyp = str(r.ref_word), str(r.hyp_word)
    if ref.replace(' ','') == hyp.replace(' ',''): return 'spacing'
    if ref in hyp or hyp in ref: return 'word split/join or truncation'
    ops = json.loads(r.char_ops)
    reps = [(o[1],o[2]) for o in ops if o[0]=='replace']
    reps = [(a[i],b[i]) for a,b in reps for i in range(min(len(a),len(b)))]
    other = [o for o in ops if o[0]!='replace']
    if reps and any(p in RETRO for p in reps): return 'retroflex vs dental'
    if reps and any(p in PA for p in reps): return 'Perso-Arabic consonant merged (Hindi-like)'
    ins_del = ''.join(o[1]+o[2] for o in other)
    if not reps and set(ins_del) <= set('ھ'): return 'aspiration added/dropped'
    if (reps and all(a in 'نں' and b in 'نں' for a,b in reps)) or (not reps and set(ins_del) <= set('ںن')): return 'nasalisation'
    if reps and all(homo(a,b) for a,b in reps) and not other: return 'spelling variant (same sound)'
    if not reps and set(ins_del) <= set('اوی'): return 'long vowel letter added/dropped'
    if len(ops) >= max(2, len(ref)//2): return 'different word'
    return 'other consonant/vowel error'
d['category'] = d.apply(cat, axis=1)
d.to_csv('/mnt/project-files/tallip_resubmission/experiments/e2b_word_error_categories.csv', index=False)
t = d.pivot_table(index='category', columns='system', values='item', aggfunc='count', fill_value=0)
print(t); print(d.groupby('system').size())
for c in t.index:
    print('\n##', c)
    print(d[d.category==c][['system','domain','ref_word','hyp_word']].drop_duplicates(['ref_word','hyp_word']).head(8).to_string(index=False))
