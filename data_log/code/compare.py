"""Pick the best detector on contest VALIDATION people, then score only the baseline and the winner on unseen people.
Rule fixed in advance: most freezes caught within 2 s at <=80 false alarms/hour on validation. Options within 1 point
of the best count as ties, and the simplest tied option wins (order of SYSTEMS, then order of RULES)."""
import sys, json, numpy as np, pandas as pd, torch
from pathlib import Path
B=Path('/path/to/workdir'); sys.path.insert(0,str(B/'fix'))
from sklearn.metrics import roc_auc_score
from freezeguard.datasets import load
from freezeguard.metrics import detection_event_metrics as dem, pick_detection_threshold as pick
from freezeguard.models import build_model
from freezeguard.train import score_windows
from freezeguard.windows import WindowSpec, recordings_from
DATA=B/'repo/data/processed'; SPEC=WindowSpec(win_s=2.); BUD=80
def roll(k,how): return lambda x:getattr(pd.Series(x).rolling(k,min_periods=1),how)().to_numpy()
SMOOTH={'as is':lambda x:x,'mean of 2':roll(2,'mean')}   # longer smoothing dropped: reaction delay is the main weakness
RULES={(n,q):f for q in (5.,3.,2.) for n,f in SMOOTH.items()}   # q = quiet seconds after a buzz; order = simplest first
def auc(st):
    y=np.concatenate([s['fog_now'][s['valid']] for s in st]); p=np.concatenate([s['scores'][s['valid']] for s in st]); return roc_auc_score(y,p)
def apply(st,f): return [{**s,'scores':f(s['scores'])} for s in st]
def blend(many): return [{**g[0],'scores':np.mean([x['scores'] for x in g],axis=0)} for g in zip(*many)]
def summary(st,thr,q=5.):
    m=dem(st,thr,q); return dict(auroc=auc(st),caught_2s=m['within_2s'],caught_2s_still_freezing=m['within_2s_still_freezing'],long_caught_2s=m['long_within_2s'],fa_per_h=m['false_alarms_per_hour'],precision=m['precision'],delay_s=m['median_delay_s'],freezes=m['freezes'],long_freezes=m['long_freezes'])
def people(st,subj,thr,q=5.):
    g={}
    for s in st: g.setdefault(subj[s['recording_id']],[]).append(s)
    out=[]
    for k,v in g.items():
        m=dem(v,thr,q); n=m['freezes']; h=sum(s['quiet_h'] for s in v); out.append([n,(m['within_2s']*n if n else 0),m['long_freezes'],(m['long_within_2s']*m['long_freezes'] if m['long_freezes'] else 0),(m['false_alarms_per_hour']*h if h else 0),h])
    return np.array(out,float)
def ci(a,b,n=5000):
    """a, b: lists (one per seed) of per-person count tables, same people. Resample people."""
    r=np.random.default_rng(0); a,b=np.mean(a,0),np.mean(b,0); i=r.integers(0,len(a),(n,len(a)))
    f=lambda z:np.stack([z[i][:,:,1].sum(1)/z[i][:,:,0].sum(1),z[i][:,:,3].sum(1)/z[i][:,:,2].sum(1),z[i][:,:,4].sum(1)/z[i][:,:,5].sum(1)])
    d=f(b)-f(a); return {k:[np.round(np.nanquantile(x,q),3) for q in(.025,.975)] for k,x in zip(('caught_2s','long_caught_2s','fa_per_h'),d)}
def build(models,recs):
    s={k:[score_windows(m,recs,SPEC,'cpu') for m in v] for k,v in models.items()}
    return {'baseline, single':s['base'],'fair sampling, single':s['ep'],'fair + fast, single':s['fast'],'baseline, 3 blended':[blend(s['base'])],'fair sampling, 3 blended':[blend(s['ep'])],'fair + fast, 3 blended':[blend(s['fast'])]}
def select(val):
    rows=[]
    for sy,runs in val.items():
        for ru,f in RULES.items():
            z=[]
            for st in runs: t=apply(st,f); z.append(summary(t,pick(t,BUD,ru[1])['threshold'],ru[1]))
            rows.append(dict(system=sy,rule=ru[0],quiet_s=ru[1],**pd.DataFrame(z).mean().to_dict()))
    d=pd.DataFrame(rows); w=d[d.caught_2s>=d.caught_2s.max()-.01].iloc[0]; return d,(w.system,(w.rule,w.quiet_s))
def final(val,tests,win,subj):
    rows=[]; cis={}
    for name,st in tests.items():
        tab={}
        for tag,(sy,ru) in (('baseline',('baseline, single',('as is',5.))),('winner',win)):
            f=RULES[ru]; z=[]; tab[tag]=[]
            for v,t in zip(val[sy],st[sy]):
                thr=pick(apply(v,f),BUD,ru[1])['threshold']; t=apply(t,f); z.append(summary(t,thr,ru[1])); tab[tag].append(people(t,subj,thr,ru[1]))
            rows.append(dict(set=name,version=tag,**pd.DataFrame(z).mean().to_dict()))
        fi=[[{**s,'scores':s['fi']} for s in q[0]] for q in (val['baseline, single'],st['baseline, single'])]
        rows.append(dict(set=name,version='freeze index',**summary(fi[1],pick(fi[0],BUD)['threshold']))); cis[name]=ci(tab['baseline'],tab['winner'])
    return pd.DataFrame(rows),cis
def net(p=None,seed=0):
    torch.manual_seed(seed); m=build_model('my_cnn')
    if p: m.load_state_dict(torch.load(p/'model.pt',map_location='cpu'))
    return m
def main(smoke=False):
    ext={k:recordings_from(*load(n,DATA)) for k,n in (('FoG-STAR','fogstar'),('Daphnet','daphnet'))}
    if smoke:
        f=ext['FoG-STAR']; models={'base':[net(seed=i) for i in range(2)],'ep':[net(seed=i) for i in range(2,4)],'fast':[net(seed=i) for i in range(4,6)]}; vr=f[:50]; tr={'half':f[50:]}
    else:
        s,r=load('contest',DATA); r=r[r.dataset!='contest_notype']; s=s[s.recording_id.isin(set(r.recording_id))]; c=recordings_from(s,r); del s
        P={'base':[B/f'repo/outputs/detect_v1_s{i}' for i in range(3)],'ep':[B/f'fix/outputs/detect_ep_s{i}' for i in range(3)],'fast':[B/f'fix/outputs/detect_fast_s{i}' for i in range(3)]}
        import time,subprocess
        while not all((p/'results.csv').exists() for p in P['fast']):
            if subprocess.run(['pgrep','-f','detect_fast_s[0-2]'],capture_output=True).returncode: time.sleep(5); assert all((p/'results.csv').exists() for p in P['fast']),'fast training stopped early'
            time.sleep(5)
        sp=[json.loads((p/'results.json').read_text())['split'] for v in P.values() for p in v]; assert all(x==sp[0] for x in sp)
        models={k:[net(p) for p in v] for k,v in P.items()}; vr=[x for x in c if x.subject_id in set(sp[0]['val'])]; tr={'Contest (unseen people)':[x for x in c if x.subject_id in set(sp[0]['test'])],**ext}
    val=build(models,vr); d,win=select(val); print('VALIDATION'); print(d.round(3).to_string(index=False)); print('\nWINNER (chosen on validation only):',win)
    subj={x.recording_id:x.subject_id for v in tr.values() for x in v}; t,cis=final(val,{k:build(models,v) for k,v in tr.items()},win,subj)
    print('\nUNSEEN PEOPLE'); print(t.round(3).to_string(index=False)); print('\nwinner minus baseline, 95% range over people'); [print(k,v) for k,v in cis.items()]
    if not smoke: O=B/'fix/outputs/compare'; O.mkdir(parents=True,exist_ok=True); d.to_csv(O/'validation.csv',index=False); t.to_csv(O/'unseen.csv',index=False); (O/'winner.json').write_text(json.dumps(dict(winner=win,ci={k:{a:list(map(float,b)) for a,b in v.items()} for k,v in cis.items()})))
if __name__=='__main__': main('--smoke' in sys.argv)
