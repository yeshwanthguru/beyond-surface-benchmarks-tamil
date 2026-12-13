"""Figure 4 of the paper (English stage vs. ability; before/after Tamil training; model scale).
Run analyze_latent.py first. Usage: python fig_latent.py [results folder]"""
import os, sys
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "experiment_b_latent_language", "results_logit_lens")
R = pd.read_csv(os.path.join(OUT, "R.csv"))
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888','axes.labelcolor':'#333','xtick.color':'#555','ytick.color':'#555','pdf.fonttype':42})
fig,ax=plt.subplots(1,3,figsize=(7.2,2.55),gridspec_kw={'width_ratios':[1.15,1,1]})
a=ax[0]; a.grid(color='#e6e6e6',lw=0.6); a.set_axisbelow(True)
a.scatter(R.cloze_acc,R.cloze_rel,s=34,color='#257de0',edgecolor='white',linewidth=1.2,zorder=3)
zero=['Llama-3.2-1B','Qwen2.5-1.5B','Llama-2-7B','Mistral-7B','Qwen3-4B']
off={'Gemma-3-1B':(6,-4),'BLOOM-1.7B':(6,-9),'Sarvam-1':(-14,-11),'Llama-3.2-3B':(6,2),'Gemma-3-4B':(-40,4),
'Tamil-LLaMA-7B':(6,1),'Aya-Expanse-8B':(4,6)}
for _,r in R.iterrows():
    if r.model in zero: continue
    a.annotate(r.model,(r.cloze_acc,r.cloze_rel),xytext=off.get(r.model,(4,3)),textcoords='offset points',fontsize=6.3,color='#333')
a.annotate('Llama-3.2-1B, Qwen2.5-1.5B,\nLlama-2-7B, Mistral-7B',(0.008,0.015),xytext=(0.31,0.015),textcoords='data',fontsize=6.3,color='#333',arrowprops=dict(arrowstyle='-',color='#999',lw=0.6,shrinkA=1,shrinkB=3))
q=R[R.model=='Qwen3-4B'].iloc[0]
a.annotate('Qwen3-4B',(q.cloze_acc,q.cloze_rel),xytext=(0.30,0.29),textcoords='data',fontsize=6.3,color='#333',arrowprops=dict(arrowstyle='-',color='#999',lw=0.6,shrinkA=1,shrinkB=3))
rho,p=spearmanr(R.cloze_acc,R.cloze_rel)
a.set_xlabel('accuracy, Tamil description task'); a.set_ylabel('relative English score'); a.set_xlim(-0.03,0.66); a.set_ylim(-0.05,0.85)
a.set_title(f'(a) English stage vs. ability ($\\rho$={rho:.2f})',fontsize=8,loc='left')
def pair(a,ma,mb,lab_a,lab_b,title):
    for m,lab,c in [(ma,lab_a,'#8a8f98'),(mb,lab_b,'#f47230')]:
        L=pd.read_csv(f"{D}/layers_{m.replace('/','_')}.csv"); L=L[(L.task=='cloze')&(L.layer>0)].sort_values('rel_depth')
        a.plot(L.rel_depth,L.p_en_strict_any,color=c,lw=2,label=f'{lab}: English')
        a.plot(L.rel_depth,L.p_ta_word,color=c,lw=1.6,ls=(0,(3,2)),label=f'{lab}: Tamil')
    a.grid(color='#e6e6e6',lw=0.6); a.set_axisbelow(True); a.set_ylim(-0.02,1.0); a.set_xlim(0,1.01)
    a.set_xlabel('relative layer depth'); a.set_title(title,fontsize=8,loc='left'); a.legend(fontsize=6,frameon=False,loc='upper left',handlelength=2.2)
pair(ax[1],'meta-llama/Llama-2-7b-hf','abhinand/tamil-llama-7b-base-v0.1','Llama-2-7B','Tamil-LLaMA','(b) before/after Tamil training')
pair(ax[2],'google/gemma-3-1b-pt','google/gemma-3-4b-pt','Gemma-3-1B','Gemma-3-4B','(c) model scale')
ax[1].set_ylabel('probability (logit lens)')
fig.tight_layout(w_pad=1.2); fig.savefig(os.path.join(OUT,'fig_latent.pdf')); fig.savefig(os.path.join(OUT,'fig_latent.png'),dpi=200)
print('spearman',rho,p)
