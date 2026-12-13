"""Per-model statistics for Experiment B (logit lens): relative English scores, accuracy, peak depth,
the depth at which the Tamil answer reaches half its final probability, and correct-vs-incorrect tests
with Holm correction. Writes out/R.csv (per model) and out/T.csv (tests).

Usage: python analyze_latent.py [results folder, default ../experiment_b_latent_language/results_logit_lens]
"""
import os, sys, glob
import pandas as pd, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "experiment_b_latent_language", "results_logit_lens")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(OUT, exist_ok=True)
s=pd.read_csv(f'{D}/summary.csv')
names={'google/gemma-3-1b-pt':'Gemma-3-1B','meta-llama/Llama-3.2-1B':'Llama-3.2-1B','Qwen/Qwen2.5-1.5B':'Qwen2.5-1.5B','bigscience/bloom-1b7':'BLOOM-1.7B',
'sarvamai/sarvam-1':'Sarvam-1','meta-llama/Llama-3.2-3B':'Llama-3.2-3B','google/gemma-3-4b-pt':'Gemma-3-4B','Qwen/Qwen3-4B':'Qwen3-4B',
'meta-llama/Llama-2-7b-hf':'Llama-2-7B','abhinand/tamil-llama-7b-base-v0.1':'Tamil-LLaMA-7B','mistralai/Mistral-7B-v0.3':'Mistral-7B','CohereLabs/aya-expanse-8b':'Aya-Expanse-8B'}
order=list(names)
rows=[]
for m in order:
    L=pd.read_csv(glob.glob(f"{D}/layers_{m.replace('/','_')}.csv")[0])
    r={'model':names[m]}
    for t in ['translation','repetition','cloze']:
        x=s[(s.model==m)&(s.task==t)].iloc[0]
        r[t+'_rel']=x.relative_english_strict; r[t+'_acc']=x.word_accuracy; r[t+'_depth']=x.peak_mid_rel_depth
        r[t+'_pc']=x.p_correct_vs_wrong; r[t+'_c']=x.mean_peak_strict_correct; r[t+'_w']=x.mean_peak_strict_wrong
        r[t+'_nc']=x.n_correct; r[t+'_nw']=x.n_wrong; r[t+'_pctl']=x.p_above_unrelated; r['cov']=x.share_with_strict_token
        lt=L[L.task==t].sort_values('layer'); fin=lt.p_ta_word.iloc[-1]
        r[t+'_tahalf']=lt[lt.p_ta_word>=fin/2].rel_depth.iloc[0]
    r['layers']=int(x.layers); rows.append(r)
R=pd.DataFrame(rows)
# correct vs wrong tests with >=5 per group
T=[]
for _,r in R.iterrows():
    for t in ['translation','cloze']:
        if r[t+'_nc']>=5 and r[t+'_nw']>=5 and not np.isnan(r[t+'_pc']):
            T.append((r.model,t,r[t+'_c'],r[t+'_w'],r[t+'_pc'],int(r[t+'_nc']),int(r[t+'_nw'])))
T=pd.DataFrame(T,columns=['model','task','c','w','p','nc','nw']).sort_values('p').reset_index(drop=True)
m=len(T); adj=[]; run=0
for i,p in enumerate(T.p): run=max(run,min(1,(m-i)*p)); adj.append(run)
T['p_holm']=adj
print(R[['model','layers','translation_rel','repetition_rel','cloze_rel','cloze_acc','translation_acc','cloze_depth','translation_depth','cov']].round(3).to_string())
print('\nTamil half depth range', R[[c for c in R if c.endswith('_tahalf')]].min().min(), R[[c for c in R if c.endswith('_tahalf')]].max().max())
print(R[['model']+[c for c in R if c.endswith('_tahalf')]].to_string())
print('\n',T.round(4).to_string()); print('correct>wrong:',(T.c>T.w).sum(),'of',m)
print('max p vs control (excluding Qwen2.5 rep/cloze):')
pc=[(r.model,t,r[t+'_pctl']) for _,r in R.iterrows() for t in ['translation','repetition','cloze']]
print(sorted(pc,key=lambda z:-z[2])[:6])
R.to_csv(os.path.join(OUT,'R.csv'),index=False); T.to_csv(os.path.join(OUT,'T.csv'),index=False)
