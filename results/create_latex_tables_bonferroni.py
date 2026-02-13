import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
from scipy.stats import wilcoxon

import warnings
warnings.filterwarnings('ignore')



print(r'''
%%% INIZIO COMANDI LATEX PER SIMBOLI NELLE TABELLE %%%
\newcommand{\mywhitesquare}{\raisebox{+0.08em}{\scalebox{0.9}{$\square$}}}
\newcommand{\myblacksquare}{\raisebox{+0.08em}{\scalebox{0.9}{$\blacksquare$}}}
\newcommand{\mywhitecircle}{\raisebox{-0.0em}{\scalebox{1.6}{$\circ$}}}
\newcommand{\myblackcircle}{\raisebox{-0.0em}{\scalebox{1.6}{$\bullet$}}}
%%% FINE COMANDI LATEX PER SIMBOLI NELLE TABELLE %%%
''')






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

#A1) MEDIANS
tab = pd.pivot_table( data    = df,
                      values  = 'rpd',
                      index   = 'inst',
                      columns = 'alg',
                      aggfunc = 'median' )
tab = tab.astype(str)
def get_add_significance_mark(df):
    def add_significance_mark(row):
        #ottieni nome istanza
        inst = row.name
        #ottieni tutte le fitness e mediana
        ea_fits  = df.query(f'inst=="{inst}" and alg=="fat_ea_rnd"').fit.to_numpy()
        ea_med   = float(row['fat_ea_rnd'])
        rls_fits  = df.query(f'inst=="{inst}" and alg=="fat_rls_rnd"').fit.to_numpy()
        rls_med   = float(row['fat_rls_rnd'])
        umm_fits  = df.query(f'inst=="{inst}" and alg=="umm_rnd"').fit.to_numpy()
        umm_med   = float(row['umm_rnd'])
        cego_fits = df.query(f'inst=="{inst}" and alg=="cego_rnd"').fit.to_numpy()
        cego_med  = float(row['cego_rnd'])
        rs_fits   = df.query(f'inst=="{inst}" and alg=="rs"').fit.to_numpy()
        rs_med    = float(row['rs'])
        #mann whitney tests:
        #1) ea vs rls
        row['fat_ea_rnd']  = f'{ea_med:.2f} '
        row['fat_rls_rnd'] = f'{rls_med:.2f} '
        _,p = mannwhitneyu(ea_fits,rls_fits)
        if p>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['fat_ea_rnd']  += r'\phantom{\mywhitecircle}'
            row['fat_rls_rnd'] += r'\phantom{\mywhitesquare}'
        else:
            row['fat_ea_rnd']  += r'\mywhitecircle' if ea_med<rls_med else r'\myblackcircle'
            row['fat_rls_rnd'] += r'\myblacksquare' if ea_med<rls_med else r'\mywhitesquare'
        #2) ea/rls vs umm
        row['umm_rnd'] = f'{umm_med:.2f} '
        _,p_ea  = mannwhitneyu(ea_fits,umm_fits)
        _,p_rls = mannwhitneyu(rls_fits,umm_fits)
        if p_ea>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['umm_rnd'] += r'\phantom{\mywhitesquare}'
        else:
            row['umm_rnd'] += r'\myblacksquare' if ea_med<umm_med else r'\mywhitesquare'
        if p_rls>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['umm_rnd'] += r'\phantom{\mywhitecircle}'
        else:
            row['umm_rnd'] += r'\myblackcircle' if rls_med<umm_med else r'\mywhitecircle'
        #3) ea/rls vs cego
        row['cego_rnd'] = f'{cego_med:.2f} '
        _,p_ea  = mannwhitneyu(ea_fits,cego_fits)
        _,p_rls = mannwhitneyu(rls_fits,cego_fits)
        if p_ea>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['cego_rnd'] += r'\phantom{\mywhitesquare}'
        else:
            row['cego_rnd'] += r'\myblacksquare' if ea_med<cego_med else r'\mywhitesquare'
        if p_rls>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['cego_rnd'] += r'\phantom{\mywhitecircle}'
        else:
            row['cego_rnd'] += r'\myblackcircle' if rls_med<cego_med else r'\mywhitecircle'
        #4) ea/rls vs rs
        row['rs'] = f'{rs_med:.2f} '
        _,p_ea  = mannwhitneyu(ea_fits,rs_fits)
        _,p_rls = mannwhitneyu(rls_fits,rs_fits)
        if p_ea>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['rs'] += r'\phantom{\mywhitesquare}'
        else:
            row['rs'] += r'\myblacksquare' if ea_med<rs_med else r'\mywhitesquare'
        if p_rls>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['rs'] += r'\phantom{\mywhitecircle}'
        else:
            row['rs'] += r'\myblackcircle' if rls_med<rs_med else r'\mywhitecircle'
        #ritorna nuova riga
        return row
    return add_significance_mark
tab = tab.apply(get_add_significance_mark(df), axis=1)
tab.reset_index(inplace=True)
tab = tab[ ['inst','fat_ea_rnd','fat_rls_rnd','umm_rnd','cego_rnd','rs'] ]
tab.sort_values(by='inst', inplace=True)
tab.rename( columns = { 'inst':         r'\textbf{Instance}',
                        'fat_ea_rnd':   r'$\myblacksquare$ \textbf{FAT-EA} \phantom{\mywhitecircle}',
                        'fat_rls_rnd':  r'$\myblackcircle$ \textbf{FAT-RLS} \phantom{\mywhitesquare}',
                        'umm_rnd':      r'\textbf{UMM} \phantom{\mywhitesquare \mywhitecircle}',
                        'cego_rnd':     r'\textbf{CEGO} \phantom{\mywhitesquare \mywhitecircle}',
                        'rs':           r'\textbf{RS} \phantom{\mywhitesquare \mywhitecircle}' }, 
            inplace=True )
print('\n\n' + '#'*20)
caption = r'Median Relative Percentage Deviations on Black-box Experiments. Algorithms marked with $\myblacksquare$ or $\mywhitesquare$ are significantly outperformed by or outperform FAT-EA, respectively. Algorithms marked with $\myblackcircle$ or $\mywhitecircle$ are significantly outperformed by or outperform FAT-RLS, respectively.'
label = r'tab:bb_median'
latex = tab.to_latex(index=False, column_format='crrrrr', caption=caption, label=label)
latex = latex.replace(r'\begin{tabular}', r'\begin{tabular*}{\textwidth}')
latex = latex.replace(r'{crrrrr}', r'{@{\extracolsep\fill}crrrrr}')
latex = latex.replace(r'\end{tabular}', r'\end{tabular*}')
latex = latex.replace(r'\begin{table}', r'\begin{table}[!htbp]')
latex = latex.replace(r'\phantom{\mywhitesquare} \phantom{\mywhitecircle}', r'\phantom{\mywhitesquare \mywhitecircle}')
print(latex)
print('#'*20)

#A2) BESTS
tab = pd.pivot_table( data    = df,
                      values  = 'fit',
                      index   = 'inst',
                      columns = 'alg',
                      aggfunc = 'min' )
tab.reset_index(inplace=True)
tab = tab[ ['inst','fat_ea_rnd','fat_rls_rnd','umm_rnd','cego_rnd','rs'] ]
tab.sort_values(by='inst', inplace=True)
tab = tab.astype(str)
def add_bold(row):
    ea_fit   = float(row['fat_ea_rnd'])
    fat_fit  = float(row['fat_rls_rnd'])
    umm_fit  = float(row['umm_rnd'])
    cego_fit = float(row['cego_rnd'])
    rs_fit  = float(row['rs'])
    best_fit = min(ea_fit,fat_fit,umm_fit,cego_fit,rs_fit)
    row['fat_ea_rnd'] = f'{ea_fit:.1f}' if ea_fit!=best_fit else r'\textbf{' + f'{ea_fit:.1f}' + '}'
    row['fat_rls_rnd'] = f'{fat_fit:.1f}' if fat_fit!=best_fit else r'\textbf{' + f'{fat_fit:.1f}' + '}'
    row['umm_rnd'] = f'{umm_fit:.1f}' if umm_fit!=best_fit else r'\textbf{' + f'{umm_fit:.1f}' + '}'
    row['cego_rnd'] = f'{cego_fit:.1f}' if cego_fit!=best_fit else r'\textbf{' + f'{cego_fit:.1f}' + '}'
    row['rs'] = f'{rs_fit:.1f}' if rs_fit!=best_fit else r'\textbf{' + f'{rs_fit:.1f}' + '}'
    return row
tab = tab.apply(add_bold, axis=1)
tab.rename( columns = { 'inst':         r'\textbf{Instance}',
                        'fat_ea_rnd':   r'\textbf{FAT-EA}',
                        'fat_rls_rnd':  r'\textbf{FAT-RLS}',
                        'umm_rnd':      r'\textbf{UMM}',
                        'cego_rnd':     r'\textbf{CEGO}',
                        'rs':           r'\textbf{RS}' }, 
            inplace=True )
print('\n\n' + '#'*20)
caption = "Best Objective Values on Black-box Experiments. Bolded results represent the best performance for each instance."
label = r'tab:bb_best'
latex = tab.to_latex(index=False, column_format='crrrrr', caption=caption, label=label)
latex = latex.replace(r'\begin{tabular}', r'\begin{tabular*}{\textwidth}')
latex = latex.replace(r'{crrrrr}', r'{@{\extracolsep\fill}crrrrr}')
latex = latex.replace(r'\end{tabular}', r'\end{tabular*}')
latex = latex.replace(r'\begin{table}', r'\begin{table}[!htbp]')
print(latex)
print('#'*20)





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

#B1) MEDIANS
tab = pd.pivot_table( data    = df,
                      values  = 'rpd',
                      index   = 'inst',
                      columns = 'alg',
                      aggfunc = 'median' )
tab = tab.astype(str)
def get_add_significance_mark(df):
    def add_significance_mark(row):
        #ottieni nome istanza
        inst = row.name
        #ottieni tutte le fitness e mediana
        ea_fits  = df.query(f'inst=="{inst}" and alg=="fat_ea_heu"').fit.to_numpy()
        ea_med   = float(row['fat_ea_heu'])
        rls_fits  = df.query(f'inst=="{inst}" and alg=="fat_rls_heu"').fit.to_numpy()
        rls_med   = float(row['fat_rls_heu'])
        umm_fits  = df.query(f'inst=="{inst}" and alg=="umm_heu"').fit.to_numpy()
        umm_med   = float(row['umm_heu'])
        cego_fits = df.query(f'inst=="{inst}" and alg=="cego_heu"').fit.to_numpy()
        cego_med  = float(row['cego_heu'])
        gnn_fits  = np.array( df.query(f'inst=="{inst}" and alg=="gnn"').fit.to_list() * 30 ) #replico l'unico risultato 30 volte
        #gnn_fits = df.query(f'inst=="{inst}" and alg=="gnn"').fit.to_numpy()
        gnn_med   = float(row['gnn'])
        #mann whitney tests:
        #1) ea vs rls
        row['fat_ea_heu']  = f'{ea_med:.2f} '
        row['fat_rls_heu'] = f'{rls_med:.2f} '
        _,p = mannwhitneyu(ea_fits,rls_fits)
        if p>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['fat_ea_heu']  += r'\phantom{\mywhitecircle}'
            row['fat_rls_heu'] += r'\phantom{\mywhitesquare}'
        else:
            row['fat_ea_heu']  += r'\mywhitecircle' if ea_med<rls_med else r'\myblackcircle'
            row['fat_rls_heu'] += r'\myblacksquare' if ea_med<rls_med else r'\mywhitesquare'
        #2) ea/rls vs umm
        row['umm_heu'] = f'{umm_med:.2f} '
        _,p_ea  = mannwhitneyu(ea_fits,umm_fits)
        _,p_rls = mannwhitneyu(rls_fits,umm_fits)
        if p_ea>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['umm_heu'] += r'\phantom{\mywhitesquare}'
        else:
            row['umm_heu'] += r'\myblacksquare' if ea_med<umm_med else r'\mywhitesquare'
        if p_rls>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['umm_heu'] += r'\phantom{\mywhitecircle}'
        else:
            row['umm_heu'] += r'\myblackcircle' if rls_med<umm_med else r'\mywhitecircle'
        #3) ea/rls vs cego
        row['cego_heu'] = f'{cego_med:.2f} '
        _,p_ea  = mannwhitneyu(ea_fits,cego_fits)
        _,p_rls = mannwhitneyu(rls_fits,cego_fits)
        if p_ea>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['cego_heu'] += r'\phantom{\mywhitesquare}'
        else:
            row['cego_heu'] += r'\myblacksquare' if ea_med<cego_med else r'\mywhitesquare'
        if p_rls>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['cego_heu'] += r'\phantom{\mywhitecircle}'
        else:
            row['cego_heu'] += r'\myblackcircle' if rls_med<cego_med else r'\mywhitecircle'
        #4) ea/rls vs gnn
        row['gnn'] = f'{gnn_med:.2f} '
        _,p_ea  = mannwhitneyu(ea_fits,gnn_fits)
        _,p_rls = mannwhitneyu(rls_fits,gnn_fits)
        if p_ea>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['gnn'] += r'\phantom{\mywhitesquare}'
        else:
            row['gnn'] += r'\myblacksquare' if ea_med<gnn_med else r'\mywhitesquare'
        if p_rls>0.05/70: #BONFERRONI CORRECTION (A TOTAL OF 70 COMPARISONS ARE PERFORMED)
            row['gnn'] += r'\phantom{\mywhitecircle}'
        else:
            row['gnn'] += r'\myblackcircle' if rls_med<gnn_med else r'\mywhitecircle'
        #ritorna nuova riga
        return row
    return add_significance_mark
tab = tab.apply(get_add_significance_mark(df), axis=1)
tab.reset_index(inplace=True)
tab = tab[ ['inst','fat_ea_heu','fat_rls_heu','umm_heu','cego_heu','gnn'] ]
tab.sort_values(by='inst', inplace=True)
tab.rename( columns = { 'inst':         r'\textbf{Instance}',
                        'fat_ea_heu':   r'$\myblacksquare$ \textbf{FAT-EA} \phantom{\mywhitecircle}',
                        'fat_rls_heu':  r'$\myblackcircle$ \textbf{FAT-RLS} \phantom{\mywhitesquare}',
                        'umm_heu':      r'\textbf{UMM} \phantom{\mywhitesquare \mywhitecircle}',
                        'cego_heu':     r'\textbf{CEGO} \phantom{\mywhitesquare \mywhitecircle}',
                        'gnn':           r'\textbf{GNN} \phantom{\mywhitesquare \mywhitecircle}' }, 
            inplace=True )
print('\n\n' + '#'*20)
caption = r'Median Relative Percentage Deviations on Informed Experiments. Algorithms marked with $\myblacksquare$ or $\mywhitesquare$ are significantly outperformed by or outperform FAT-EA, respectively. Algorithms marked with $\myblackcircle$ or $\mywhitecircle$ are significantly outperformed by or outperform FAT-RLS, respectively.'
label = r'tab:inf_median'
latex = tab.to_latex(index=False, column_format='crrrrr', caption=caption, label=label)
latex = latex.replace(r'\begin{tabular}', r'\begin{tabular*}{\textwidth}')
latex = latex.replace(r'{crrrrr}', r'{@{\extracolsep\fill}crrrrr}')
latex = latex.replace(r'\end{tabular}', r'\end{tabular*}')
latex = latex.replace(r'\begin{table}', r'\begin{table}[!htbp]')
latex = latex.replace(r'\phantom{\mywhitesquare} \phantom{\mywhitecircle}', r'\phantom{\mywhitesquare \mywhitecircle}')
print(latex)
print('#'*20)

#B2) BESTS
tab = pd.pivot_table( data    = df,
                      values  = 'fit',
                      index   = 'inst',
                      columns = 'alg',
                      aggfunc = 'min' )
tab.reset_index(inplace=True)
tab = tab[ ['inst','fat_ea_heu','fat_rls_heu','umm_heu','cego_heu','gnn'] ]
tab.sort_values(by='inst', inplace=True)
tab = tab.astype(str)
def add_bold(row):
    ea_fit  = float(row['fat_ea_heu'])
    fat_fit  = float(row['fat_rls_heu'])
    umm_fit  = float(row['umm_heu'])
    cego_fit = float(row['cego_heu'])
    gnn_fit  = float(row['gnn'])
    best_fit = min(ea_fit,fat_fit,umm_fit,cego_fit,gnn_fit)
    row['fat_ea_heu'] = f'{ea_fit:.1f}' if ea_fit!=best_fit else r'\textbf{' + f'{ea_fit:.1f}' + '}'
    row['fat_rls_heu'] = f'{fat_fit:.1f}' if fat_fit!=best_fit else r'\textbf{' + f'{fat_fit:.1f}' + '}'
    row['umm_heu'] = f'{umm_fit:.1f}' if umm_fit!=best_fit else r'\textbf{' + f'{umm_fit:.1f}' + '}'
    row['cego_heu'] = f'{cego_fit:.1f}' if cego_fit!=best_fit else r'\textbf{' + f'{cego_fit:.1f}' + '}'
    row['gnn'] = f'{gnn_fit:.1f}' if gnn_fit!=best_fit else r'\textbf{' + f'{gnn_fit:.1f}' + '}'
    return row
tab = tab.apply(add_bold, axis=1)
tab.rename( columns = { 'inst':         r'\textbf{Instance}',
                        'fat_ea_heu':   r'\textbf{FAT-EA}',
                        'fat_rls_heu':  r'\textbf{FAT-RLS}',
                        'umm_heu':      r'\textbf{UMM}',
                        'cego_heu':     r'\textbf{CEGO}',
                        'gnn':          r'\textbf{GNN}' }, 
            inplace=True )
print('\n\n' + '#'*20)
caption = "Best Objective Values on Informed Experiments. Bolded results represent the best performance for each instance."
label = r'tab:inf_best'
latex = tab.to_latex(index=False, column_format='crrrrr', caption=caption, label=label)
latex = latex.replace(r'\begin{tabular}', r'\begin{tabular*}{\textwidth}')
latex = latex.replace(r'{crrrrr}', r'{@{\extracolsep\fill}crrrrr}')
latex = latex.replace(r'\end{tabular}', r'\end{tabular*}')
latex = latex.replace(r'\begin{table}', r'\begin{table}[!htbp]')
print(latex)
print('#'*20)
