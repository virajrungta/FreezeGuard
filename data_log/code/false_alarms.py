"""What sets off the detector's false alarms? Contest VALIDATION people are the basis for decisions.
FoG-STAR is shown only because it has video activity labels (description, not for tuning). Contest test and Daphnet untouched."""
import sys, json, numpy as np, pandas as pd, torch
from pathlib import Path
B=Path('/path/to/workdir'); R=B/'repo'; sys.path.insert(0,str(R))
from freezeguard.datasets import load
from freezeguard.metrics import alarms_from_scores, pick_detection_threshold
from freezeguard.models import build_model
from freezeguard.train import score_windows
from freezeguard.windows import WindowSpec, recordings_from
H=64
def describe(rec,s):
    """One row per valid 0.5 s moment, using the signal and labels around it."""
    e=np.round(s['times_s']*H).astype(int); x=rec.x; n=x.shape[1]
    cs=np.c_[np.zeros(3),np.cumsum(x,axis=1,dtype=np.float64)]; c2=np.r_[0,np.cumsum((x.astype(np.float64)**2).sum(0))]
    mean=lambda a,b:(cs[:,b]-cs[:,a])/np.maximum(b-a,1)
    m=mean(e-2*H,e); rms=np.sqrt(np.maximum((c2[e]-c2[e-2*H])/(2*H)-(m**2).sum(0),0))
    a=mean(np.maximum(e-4*H,0),np.maximum(e-3*H,1)); b=mean(e-H,e)
    tilt=np.degrees(np.arccos(np.clip((a*b).sum(0)/(np.linalg.norm(a,axis=0)*np.linalg.norm(b,axis=0)+1e-9),-1,1)))
    d=np.diff(np.r_[0,rec.fog.astype(int),0]); on=np.flatnonzero(d==1); off=np.flatnonzero(d==-1)
    cf=np.r_[0,np.cumsum(rec.fog)]; inwin=cf[e]-cf[e-2*H]>0
    nxt=np.r_[on,10**9][np.searchsorted(on,e)]-e; i=np.searchsorted(off,e,side='right'); prev=e-np.r_[-10**9,off][i]
    return pd.DataFrame(dict(rec=rec.recording_id,subject=rec.subject_id,ds=rec.dataset,t=s['times_s'],score=s['scores'],valid=s['valid'],fog_now=s['fog_now'],rms=rms,tilt=tilt,fi=s['fi'],inwin=inwin,to_next=nxt/H,since=prev/H))
def label(d,fi_cut):
    return np.select([d.inwin,d.to_next<=2,d.since<=5,d.rms<.05,d.tilt>15,d.fi>fi_cut],['1 edge of a labelled freeze','2 freeze starts within 2 s','3 within 5 s after a freeze','4 nearly still','5 posture change (tilt >15 deg)','6 moving, trembling-like'],'7 moving, ordinary')
def alarms_flag(recs,streams,thr):
    by={r.recording_id:r for r in recs}; out=[]
    for s in streams:
        d=describe(by[s['recording_id']],s); al=alarms_from_scores(s['times_s'],s['scores'],s['valid'],thr,5.)
        d['alarm']=np.isin(s['times_s'],al); out.append(d)
    return pd.concat(out,ignore_index=True)
def table(d,col):
    q=d[d.valid&~d.fog_now]; f=q[q.alarm]
    t=pd.DataFrame(dict(false_alarms=f[col].value_counts(),share_alarms=f[col].value_counts(normalize=True),share_time=q[col].value_counts(normalize=True))).fillna(0)
    t['times_more_than_expected']=t.share_alarms/t.share_time; return t
def activity(d):
    raw=pd.read_csv(R/'data/raw/fogstar/sensor_data.csv',usecols=['activity','subjectID','sessionID','taskID'])
    g={f'fogstar/s{int(k[0]):02d}_sess{int(k[1])}_task{int(k[2])}_part1':v.activity.to_numpy() for k,v in raw.groupby(['subjectID','sessionID','taskID'],sort=False)}
    assert set(d.rec)<=set(g),'recording ids do not line up'
    N={0:'unlabelled',1:'walk',2:'sit',3:'stand',4:'sit-to-stand',5:'stand-to-sit',6:'turn',7:'turn'}; o=np.empty(len(d),object)
    for r,ix in d.groupby('rec').groups.items():
        v=g[r]; o[ix]=[N[int(a)] for a in v[np.minimum((d.t[ix].to_numpy()*60).astype(int)-1,len(v)-1)]]
    return o
def avg(ts): return pd.concat(ts).groupby(level=0).mean().round(3)
def run_set(m,recs,spec): return score_windows(m,recs,spec,'cpu')
def main():
    s,r=load('contest',R/'data/processed'); r=r[r.dataset!='contest_notype']; s=s[s.recording_id.isin(set(r.recording_id))]
    runs=[R/f'outputs/detect_v1_s{i}' for i in range(3)]; res=[json.loads((p/'results.json').read_text()) for p in runs]
    assert all(q['split']==res[0]['split'] for q in res); val=set(res[0]['split']['val'])
    r=r[r.subject_id.isin(val)]; s=s[s.recording_id.isin(set(r.recording_id))]
    types={k:g.fog_type.to_numpy() for k,g in s.groupby('recording_id',observed=True)}
    vr=recordings_from(s,r); fr=recordings_from(*load('fogstar',R/'data/processed')); T={k:[] for k in('cause','person','act','site')}; miss=[]; keep=[]
    for p,q in zip(runs,res):
        spec=WindowSpec(win_s=q['config']['win_s']); m=build_model('my_cnn'); m.load_state_dict(torch.load(p/'model.pt',map_location='cpu'))
        vs=run_set(m,vr,spec); thr=pick_detection_threshold(vs,80)['threshold']; d=alarms_flag(vr,vs,thr)
        ok=d[d.valid&~d.fog_now&~d.inwin&(d.rms>=.05)]; cut=ok.fi.quantile(.75); d['cause']=label(d,cut)
        T['cause'].append(table(d,'cause')); T['person'].append(table(d,'subject')); T['site'].append(table(d,'ds'))
        f=alarms_flag(fr,run_set(m,fr,spec),thr); f['act']=activity(f); T['act'].append(table(f,'act'))
        keep.append(d[d.alarm&~d.fog_now].assign(run=p.name))
        at={k:g.t[g.alarm].to_numpy() for k,g in d.groupby('rec')}
        for x in vr:
            z=np.diff(np.r_[0,x.fog.astype(int),0]); al=at.get(x.recording_id,np.zeros(0))
            for a,b in zip(np.flatnonzero(z==1),np.flatnonzero(z==-1)):
                miss.append(dict(run=p.name,subject=x.subject_id,length=pd.cut([(b-a)/H],[0,1,2,3,5,10,1e9],labels=['<1s','1-2s','2-3s','3-5s','5-10s','>10s'])[0],type={1:'start hesitation',2:'turn',3:'walking'}.get(int(types[x.recording_id][a]),'other'),caught_2s=bool(((al>=a/H)&(al<=a/H+2)).any()),caught_5s=bool(((al>=a/H)&(al<=a/H+5)).any())))
        print(p.name,'threshold',round(thr,3),'false alarms',int((d.alarm&~d.fog_now).sum()),'correct alarms',int((d.alarm&d.fog_now).sum()),flush=True)
    O=R/'outputs/false_alarms'; O.mkdir(exist_ok=True); pd.concat(keep).to_csv(O/'validation_false_alarms.csv',index=False)
    for k,n in(('cause','VALIDATION: what was happening at false alarms'),('site','VALIDATION: lab vs home'),('person','VALIDATION: by person'),('act','FoG-STAR (description only): activity at false alarms')):
        t=avg(T[k]); t.to_csv(O/f'{k}.csv'); print('\n'+n); print((t.sort_values('false_alarms',ascending=False) if k=='person' else t).to_string())
    e=pd.DataFrame(miss); e.to_csv(O/'validation_freezes.csv',index=False)
    for k in('length','type'): print('\nVALIDATION freezes caught by',k); print(e.groupby(k).agg(n=('run',lambda v:len(v)//3),caught_2s=('caught_2s','mean'),caught_5s=('caught_5s','mean')).round(3).to_string())
def smoke():
    fr=recordings_from(*load('fogstar',R/'data/processed')); torch.manual_seed(0); st=run_set(build_model('my_cnn'),fr,WindowSpec(win_s=2.))
    d=alarms_flag(fr,st,float(np.quantile(np.concatenate([s['scores'] for s in st]),.97))); d['cause']=label(d,d.fi.quantile(.75)); d['act']=activity(d)
    assert len(d)==sum(len(s['scores']) for s in st); print(table(d,'cause').round(2).to_string()); print(table(d,'act').round(2).to_string())
    print('freezing share by activity',pd.crosstab(d.act,d.fog_now,normalize='index')[True].round(2).to_dict())
if __name__=='__main__': smoke() if '--smoke' in sys.argv else main()
