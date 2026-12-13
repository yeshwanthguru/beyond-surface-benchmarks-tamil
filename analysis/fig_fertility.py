"""Figure 2 of the paper: Tamil fertility per tokenizer. Values are those of
experiment_a_tokenization/results/results_paper.csv (tokenizers with identical counts merged)."""
import os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
rows=[("Morfessor (Tamil-only)",1.61,0),("SPM-BPE 32k (Tamil-only)",1.63,0),("SPM-Unigram 32k (Tamil-only)",1.72,0),("MuRIL",1.76,1),
("SPM-BPE 16k (Tamil-only)",1.79,0),("SPM-Unigram 16k (Tamil-only)",1.84,0),("BLOOM",2.16,2),("Tamil-LLaMA",2.36,1),("Sarvam-1",2.53,1),
("Gemma 3 / Gemma 4 / Gemini 3.x",2.57,2),("Sarvam-30B",2.58,1),("XLM-R",2.58,2),("mT5",2.65,2),("GPT-4o / gpt-oss",3.30,2),("Mistral-Nemo",3.76,2),
("Qwen 3.6",4.44,2),("DeepSeek-V3 / V4",4.97,2),("Llama 4 Scout / Muse Glimmer",6.09,2),("Qwen2.5 / Qwen3",9.99,2),("Aya Expanse",10.18,2),
("Mistral-7B v0.3",10.40,2),("Llama 2",10.81,2),("Llama 3.x",12.25,2),("GPT-4 / Phi-4",12.25,2)]
cols=['#257de0','#f47230','#00b894']; labs=['Tamil-only, trained here','Indic / Tamil-adapted','General-purpose']
plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(6.2,4.6)); y=list(range(len(rows)))[::-1]
for (n,v,c),yy in zip(rows,y):
    ax.barh(yy,v,color=cols[c],height=0.72); ax.text(v+0.1,yy,f"{v:.2f}",va='center',fontsize=6.5,color='#333')
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows],fontsize=7)
ax.set_xlabel('Tamil fertility (tokens per word; lower is better)',color='#555')
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.grid(axis='x',color='#e6e6e6',lw=0.6); ax.set_axisbelow(True); ax.set_xlim(0,13.6)
ax.legend(handles=[Patch(color=c,label=l) for c,l in zip(cols,labs)],loc='upper right',frameon=True,fontsize=7)
fig.tight_layout(); out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'out'); os.makedirs(out,exist_ok=True); fig.savefig(os.path.join(out,'fig_fertility.pdf')); fig.savefig(os.path.join(out,'fig_fertility.png'),dpi=200)
