"""Rebuilds the data log from saved result files, so every number is copied by code, not typed."""
import json, shutil, subprocess, time
from pathlib import Path
import pandas as pd
B=Path('/path/to/workdir'); O=B/'repo/outputs'; L=Path('/path/to/data_log')
rows=[]
def add(f,trial,data,settings,item,metric,value,lo=None,hi=None):
    rows.append(dict(finished=time.strftime('%Y-%m-%d %H:%M',time.localtime(f.stat().st_mtime)),trial=trial,data=data,settings=settings,item=item,metric=metric,value=value,low95=lo,high95=hi))
for pre,tag,data in (('','gaps removed','FoG-STAR: 22 people, 78 of 101 freezes'),('sens_','nothing removed','FoG-STAR: 22 people, all recordings')):
    S='boosted trees, leave-one-person-out, '+tag
    f=O/(('exp24_fogstar' if not pre else 'sens_exp24')+'/results.csv')
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            if pre and r.sensors=='back': continue  # script fell back to ankle features here: not a belt result
            add(f,f'Exp 24 sensors ({tag})',data,S,f'{r.target}: {r.sensors}','AUROC',r.auroc,r.lo95,r.hi95)
    f=O/f'{pre}exp26/signs.csv'
    if f.exists():
        for r in pd.read_csv(f).itertuples(): add(f,f'Exp 26 gait signs ({tag})',data,'Wilcoxon across people, 12 signs, uncorrected',r.sign,'p value',r.p)
    f=O/f'{pre}exp26/prediction.csv'
    if f.exists():
        for r in pd.read_csv(f).itertuples(): add(f,f'Exp 26 prediction while walking ({tag})',data,S,r.features,'AUROC',r.auroc,r.lo95,r.hi95)
    f=O/f'{pre}exp28/exp28.csv'
    if f.exists():
        for r in pd.read_csv(f).itertuples(): add(f,f'Exp 28 turn context ({tag})',data,S,f'{r.scope}: {r.features}','AUROC',r.auroc,r.lo95,r.hi95)
f=O/'exp28/turn_cue.csv'
if f.exists():
    for r in pd.read_csv(f).itertuples():
        for m in ('buzz_2_5s_before','buzzes_per_hour','buzz_precision'): add(f,'Exp 28 buzz on every turn',"FoG-STAR: 78 freezes",f'turn threshold {r.turn_threshold_dps} deg/s','rule',m,getattr(r,m))
for f in sorted(O.glob('*/results.json')):          # trained networks, added automatically when they exist
    c=json.loads(f.read_text()); k=c['config']; st=f"{k['model']}, seed {k['seed']}, window {k['win_s']} s, augment {k['augment']}, best epoch {c['best_epoch']}"
    for r in c['results']:
        for grp in ('model_window','model_events','freeze_index_window','freeze_index_events'):
            for m,v in r.get(grp,{}).items(): add(f,f'Train {f.parent.name}',r['set'],st,grp,m,v)
for p in sorted(O.glob('*.csv'))+[p for d in O.iterdir() if d.is_dir() for p in d.glob('*.csv')]:
    q=L/'results'/p.relative_to(O); q.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,q)
for p in O.glob('*/results.json'): q=L/'results'/p.relative_to(O); q.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,q)
for p in (B/'mine').glob('*'):
    if p.suffix in('.py','.sh'): shutil.copy2(p,L/'code'/p.name)
(L/'code/repo_changes.patch').write_text(subprocess.run(['git','-C',str(B/'repo'),'diff'],capture_output=True,text=True).stdout)
for name,trial,keys,vals in (('exp17/exp17.csv','Exp 17 re-freeze warning',['merge_gap_s','scorer','budget_per_h'],['sensitivity','random_sensitivity','fa_per_h']),
    ('exp18/exp18.csv','Exp 18 adapting to new datasets',['variant','budget_per_h'],['window_auroc','within_2s','fa_per_h']),
    ('exp19/exp19.csv','Exp 19 per-person tuning',['task','version'],['sensitivity','fa_per_h','matched_sensitivity','matched_fa_per_h']),
    ('exp20/exp20.csv','Exp 20 gap-aware re-freeze warning',['scorer','budget_per_h'],['sensitivity','random_sensitivity','fa_per_h']),
    ('exp22/exp22.csv','Exp 22 int8 version',['version','budget_per_h'],['window_auroc','within_2s','fa_per_h']),
    ('smooth.csv','Smoothing before buzzing',['rule','budget'],['within_2s','long_within_2s','fa_per_h'])):
    f=O/name
    if f.exists():
        for k,g in pd.read_csv(f).groupby(['set']+keys):
            for m in vals: add(f,trial,k[0],'original detector, original scoring, mean of 3 runs',', '.join(f'{a}={b}' for a,b in zip(keys,k[1:])),m,g[m].mean())
f=B/'fix/outputs/hard_validation.csv'
if f.exists():
    (L/'results').mkdir(exist_ok=True); shutil.copy2(f,L/'results/hard_validation.csv')
    for q in pd.read_csv(f).to_dict('records'):
        for m in ('auroc','caught_2s','long_caught_2s','fa_per_h','precision'): add(f,'Hard negatives (validation only)','contest validation, 19 people','3 s quiet period, corrected scoring',f"{q['system']}, budget {q['budget']}",m,q[m])
C=B/'fix/outputs/compare'
if (C/'unseen.csv').exists():
    (L/'results/compare').mkdir(parents=True,exist_ok=True)
    for p in C.iterdir(): shutil.copy2(p,L/'results/compare'/p.name)
    for q in pd.read_csv(C/'unseen.csv').to_dict('records'):
        for m in ('auroc','caught_2s','long_caught_2s','fa_per_h','precision','delay_s'): add(C/'unseen.csv','Final comparison: improved vs original detector',q['set'],'corrected scoring; chosen on validation people',q['version'],m,q[m])
    for p in (B/'fix/outputs').glob('detect_*/results.*'):
        z=L/'results/improved'/p.parent.name/p.name; z.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,z)
    (L/'code/accuracy_fixes.patch').write_text(subprocess.run(['git','-C',str(B/'fix'),'diff','3478e77'],capture_output=True,text=True).stdout)
X=B/'fix/outputs'   # experiments 27, 29, 30, 31 (corrected scoring)
UN='corrected scoring, mean of runs'
for name,trial,st,keys,vals in (
    ('exp27/exp27.csv','Exp 27 model comparison (prediction)','predict a freeze 2-5 s ahead, 16 s context, mean of runs',['model'],['auroc','auroc_moving','auroc_calm','sensitivity','random_sensitivity','precision','fa_per_h']),
    ('exp29/exp29.csv','Exp 29 gentler per-person retraining','first half of each person to tune, second half to test; equal false alarms',['change','level'],['caught_2s','long_caught_2s','fa_per_h','gain_lo95','gain_hi95']),
    ('exp30/exp30.csv','Exp 30 detector + next-freeze warning',UN,['belt','budget'],['helped','random_helped','warned_before','fa_per_h','precision']),
    ('exp31/exp31.csv','Exp 31 training on a second dataset',UN,['training','scoring'],['auroc','caught_2s','long_caught_2s','fa_per_h'])):
    f=X/name
    if not f.exists() or not (f.parent/'DONE').exists(): continue   # only finished experiments
    for k,g in pd.read_csv(f).groupby(['set']+keys):
        for m in vals: add(f,trial,k[0],st,', '.join(f'{a}={b}' for a,b in zip(keys,k[1:])),m,g[m].mean())
    if trial.startswith('Exp 29'):
        v=f.parent/'validation.csv'
        for k,g in pd.read_csv(v).groupby(keys):
            for m in ('caught_2s','long_caught_2s','fa_per_h'): add(v,trial,'contest validation (used to choose)',st,', '.join(f'{a}={b}' for a,b in zip(keys,k)),m,g[m].mean())
    for q in list(f.parent.glob('*.csv'))+list(f.parent.glob('*/results.json')):
        z=L/'results'/q.relative_to(X); z.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(q,z)
f=X/'exp29/checks/summary.csv'
if f.exists():
    (L/'results/exp29/checks').mkdir(parents=True,exist_ok=True)
    for q in f.parent.glob('*.csv'): shutil.copy2(q,L/'results/exp29/checks'/q.name)
    for q in pd.read_csv(f).to_dict('records'):
        for m in ('caught_2s','long_caught_2s','fa_per_h','gain_lo95','gain_hi95'): add(f,'Exp 29 checks',q['set'],'mean of 3 runs; '+q['scoring'],f"retrained={q['retrained']}, on_data={q['on_data']}, level={q['level']}",m,q[m])
d=pd.DataFrame(rows).round(4); d.to_csv(L/'trials.csv',index=False)
t=d.groupby('trial',sort=False).agg(finished=('finished','max'),data=('data','first'),rows=('value','size'))
main=d[d.metric.eq('AUROC')&d.trial.str.contains('Exp 2[48]')&~d.item.str.startswith('walking')]
def md(x): return '| '+' | '.join(x.columns)+' |\n|'+'---|'*len(x.columns)+'\n'+'\n'.join('| '+' | '.join(map(str,v))+' |' for v in x.values)
(L/'DATA_LOG.md').write_text(f"""# FreezeGuard data log

Last updated {time.strftime('%Y-%m-%d %H:%M')}. Based on commit 3478e77 of virajrungta/FreezeGuard.
Every number is in `trials.csv`; original output files are in `results/`; my scripts and code edits are in `code/`.

## Changes

{(L/'changes.md').read_text()}
## Trials finished

{md(t.reset_index())}

## Main sensor results (AUROC: 0.5 = chance, 1.0 = perfect)

{md(main[['trial','item','value','low95','high95']])}
""")
print(len(d),'result rows;',len(t),'trials'); print(t.to_string())
