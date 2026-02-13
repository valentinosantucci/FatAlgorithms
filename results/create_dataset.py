import pandas as pd

df_old = pd.read_pickle('../risultati_ecta2024/results_ecta2024.pickle')
df_new = pd.read_pickle('ea.pickle')

df_new.loc[ df_new['parameters']=='ts=full,id=half,beta=1.2,hi=0', 'algorithm'] = 'fat_ea_rnd'
df_new.loc[ df_new['parameters']=='ts=full,id=half,beta=1.2,hi=1', 'algorithm'] = 'fat_ea_heu'
df_new.rename(columns={'instance':'inst', 'algorithm':'alg', 'fitness':'fit'}, inplace=True)
df_new = df_new[ ['inst','alg','run','fit'] ]
df_new.inst = df_new.inst.apply(lambda s: s[-5:])

df = pd.concat([df_old,df_new])

df.to_csv('results_post_ecta2024.csv', sep=';', index=False)
df.to_pickle('results_post_ecta2024.pickle')
