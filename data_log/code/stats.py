import sys, numpy as np, pandas as pd
sys.path.insert(0,'/path/to/workdir/repo')
from freezeguard.datasets import load
from freezeguard.windows import recordings_from, split_subjects, fog_onsets, label_windows, label_detect_windows, WindowSpec
rows=[]; wins=[]
for name in ('contest','fogstar','daphnet'):
    s,r=load(name)
    r=r[r.dataset!='contest_notype']; s=s[s.recording_id.isin(set(r.recording_id))]
    recs=recordings_from(s,r); del s
    if name=='contest':
        sp=split_subjects(r,seed=0); who={x:k for k,v in sp.items() for x in v}
        fr=r.groupby('subject_id').n_fog_onsets.sum()
        print('split people',{k:len(v) for k,v in sp.items()},'with freezes',{k:int((fr[v]>0).sum()) for k,v in sp.items()})
    for x in recs:
        f=np.r_[0,x.fog.astype(int),0]; d=np.diff(f); st=np.flatnonzero(d==1); en=np.flatnonzero(d==-1)
        for i,(a,b) in enumerate(zip(st,en)):
            rows.append(dict(ds=x.dataset,subj=x.subject_id,split=who.get(x.subject_id,'') if name=='contest' else 'external',dur=(b-a)/64,gap=(a-en[i-1])/64 if i else np.inf))
        for t,fn,w in (('predict',label_windows,4.),('detect',label_detect_windows,2.)):
            _,y=fn(x,WindowSpec(win_s=w)); wins.append(dict(ds=x.dataset,split=who.get(x.subject_id,'') if name=='contest' else 'external',task=t,n=len(y),pos=int(y.sum()),quiet_h=(x.valid&~x.fog).sum()/64/3600))
e=pd.DataFrame(rows); w=pd.DataFrame(wins)
e.to_csv('mine/episodes.csv',index=False)
def q(g): return pd.Series(dict(freezes=len(g),people=g.subj.nunique(),median_s=g.dur.median(),p25=g.dur.quantile(.25),p75=g.dur.quantile(.75),max_s=g.dur.max(),under_1s=(g.dur<1).mean(),over_3s=(g.dur>=3).mean(),within5s_of_prev=(g.gap<5).mean(),top3_people_share=g.subj.value_counts(normalize=True).head(3).sum()))
print(e.groupby('ds').apply(q).round(3).to_string())
print('all contest'); print(q(e[e.ds.str.startswith('contest')]).round(3).to_string())
print(e.groupby(['ds','split']).size().to_string())
z=w.groupby(['task','ds','split'])[['n','pos','quiet_h']].sum(); z['prevalence']=z.pos/z.n; print(z.round(4).to_string())
