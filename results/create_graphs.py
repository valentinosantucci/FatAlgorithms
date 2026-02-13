import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')


dfa = pd.read_pickle('results_post_ecta2024.pickle')
dfa.inst = dfa.inst.apply(lambda s: s[:2]+r'\_'+s[-2:])





#A) BLACK-BOX SETTING
df = dfa.query('alg=="fat_ea_rnd" or alg=="fat_rls_rnd" or alg=="umm_rnd" or alg=="cego_rnd" or alg=="rs"')
insts = df.inst.unique()
algs = df.alg.unique()
runs = df.run.unique()
df['rpd'] = -1.
df.set_index(['inst','alg','run'], inplace=True)
for inst in insts:
    best = df.query(f'inst=="{inst}"').fit.min()
    for alg in algs:
        for run in runs:
            if (inst,alg,run) in df.index:
                df.loc[(inst,alg,run),'rpd'] = 100 * (df.loc[(inst,alg,run)].fit - best) / best
df.reset_index(inplace=True)

df.replace( {'fat_ea_rnd': 'FAT-EA',
             'fat_rls_rnd':'FAT-RLS',
             'umm_rnd':'UMM',
             'cego_rnd':'CEGO',
             'rs':'RS'}, 
            inplace=True )

df[['n', 's']] = df['inst'].str.split(r'\\_', expand=True).astype(int)

fig = plt.figure()
ax = sns.boxplot(
            data=df, 
            x='n', 
            y='rpd', 
            hue='alg', 
            #whis=1.5, width=0.6,
            fliersize=0, 
            hue_order=['FAT-EA', 'FAT-RLS','CEGO','UMM','RS'] )
ax.set_xlabel('$n$')
ax.set_ylabel(r'Relative Percentage Deviation')
#ax.set_ylim(-1,53)
ax.legend(title='Algorithms', loc='upper left')
plt.tight_layout()
plt.savefig('boxplot_uninformed.pdf')










#B) INFORMED SETTING
df = dfa.query('alg=="fat_ea_heu" or alg=="fat_rls_heu" or alg=="umm_heu" or alg=="cego_heu" or alg=="gnn"')
insts = df.inst.unique()
algs = df.alg.unique()
runs = df.run.unique()
df['rpd'] = -1.
df.set_index(['inst','alg','run'], inplace=True)
for inst in insts:
    best = df.query(f'inst=="{inst}"').fit.min()
    for alg in algs:
        for run in runs:
            if (inst,alg,run) in df.index:
                df.loc[(inst,alg,run),'rpd'] = 100 * (df.loc[(inst,alg,run)].fit - best) / best
df.reset_index(inplace=True)

df.replace( {'fat_ea_heu':'FAT-EA',
             'fat_rls_heu':'FAT-RLS',
             'umm_heu':'UMM',
             'cego_heu':'CEGO',
             'gnn':'GNN'}, 
            inplace=True )

df[['n', 's']] = df['inst'].str.split(r'\\_', expand=True).astype(int)

fig = plt.figure()
ax = sns.boxplot(
            data=df, 
            x='n', 
            y='rpd', 
            hue='alg', 
            #whis=1.5, width=0.6,
            fliersize=0, 
            hue_order=['FAT-EA','FAT-RLS','CEGO','UMM','GNN'] )
ax.set_xlabel('$n$')
ax.set_ylabel(r'Relative Percentage Deviation')
#ax.set_ylim(-1,53)
ax.legend(title='Algorithms', loc='upper right')
plt.tight_layout()
plt.savefig('boxplot_informed.pdf')