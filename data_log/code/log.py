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
