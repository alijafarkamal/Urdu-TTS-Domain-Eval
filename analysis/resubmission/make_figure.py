import re, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
T=open('/mnt/project-files/tallip_resubmission/manuscript/results_tables_generated.tex').read()
def parse(label):
    i=T.index('label{%s}'%label); body=T[i:T.index('\\end{tabular}',i)]
    rows={}
    for d in ['Formal','Conversational','Literary','Emotional']:
        line=[l for l in body.split('\n') if l.startswith(d+' &')][0]
        cells=[c.strip() for c in line.rstrip('\\ ').split('&')[1:]]
        vals=[]
        for c in cells:
            m=re.search(r'([\d.]+) \[([\d.]+), ([\d.]+)\]',c); vals.append(tuple(map(float,m.groups())))
        rows[d]=vals
    return rows
cer=parse('tab:cer_whisper'); ut=parse('tab:utmos')
names=['Edge','Gemini','Indic Parler','MMS','Natural ref.']
cols=['#257de0','#f47230','#00b894','#f2a600','#9a9a9a']
doms=['Formal','Conversational','Literary','Emotional']
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.edgecolor':'#666666','axes.labelcolor':'#191919','xtick.color':'#191919','ytick.color':'#191919'})
fig,axs=plt.subplots(2,1,figsize=(5.4,4.6))
w=0.16; x=np.arange(4)
for ax,data,yl,title in [(axs[0],cer,'Whisper CER (lower is better)','(a) Intelligibility'),(axs[1],ut,'UTMOS (higher is better)','(b) Predicted quality')]:
    for k in range(5):
        m=[data[d][k][0] for d in doms]; lo=[data[d][k][0]-data[d][k][1] for d in doms]; hi=[data[d][k][2]-data[d][k][0] for d in doms]
        ax.bar(x+(k-2)*w,m,w*0.88,color=cols[k],label=names[k],yerr=[lo,hi],error_kw=dict(elinewidth=0.6,capsize=0,ecolor='#191919'),zorder=2)
    ax.set_xticks(x); ax.set_xticklabels(doms); ax.set_ylabel(yl); ax.set_title(title,fontsize=8.5,loc='left')
    ax.grid(axis='y',color='#e6e6e6',lw=0.5,zorder=0); ax.spines[['top','right']].set_visible(False)
axs[1].set_ylim(1,4.5)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=5,frameon=False,bbox_to_anchor=(0.5,1.0))
fig.tight_layout(rect=(0,0,1,0.95))
fig.savefig('/mnt/project-files/tallip_resubmission/manuscript/figures/fig_domain.pdf')
fig.savefig('/tmp/fig_domain.png',dpi=200)
print('ok')
