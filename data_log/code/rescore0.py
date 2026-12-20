import sys; sys.path.insert(0,'/path/to/workdir/mine')
from compare import *
from freezeguard.metrics import event_metrics, pick_threshold
s,r=load('contest',DATA); r=r[r.dataset!='contest_notype']; s=s[s.recording_id.isin(set(r.recording_id))]; c=recordings_from(s,r); del s
ext={k:recordings_from(*load(n,DATA)) for k,n in (('FoG-STAR','fogstar'),('Daphnet','daphnet'))}
for task in ('detect','predict'):
    p=B/f'repo/outputs/{task}_v1_s0'; sp=json.loads((p/'results.json').read_text())['split']; m=net(p); spec=SPEC if task=='detect' else WindowSpec(win_s=4.)
    sets={'validation':[x for x in c if x.subject_id in set(sp['val'])],'contest unseen':[x for x in c if x.subject_id in set(sp['test'])],**ext}
    st={k:score_windows(m,v,spec,'cpu') for k,v in sets.items()}; fi={k:[{**q,'scores':q['fi']} for q in v] for k,v in st.items()}; rows=[]
    for tag,z in (('model',st),('freeze index',fi)):
        if task=='detect': thr=pick(z['validation'],80)['threshold']
        else: thr=pick_threshold(z['validation'],2,5,80)['threshold']
        for k,v in z.items():
            if task=='detect':
                d=summary(v,thr); subj={x.recording_id:x.subject_id for x in sets[k]}; q=people(v,subj,thr); i=np.random.default_rng(0).integers(0,len(q),(5000,len(q))); d['caught_lo'],d['caught_hi']=np.nanquantile(q[i][:,:,1].sum(1)/q[i][:,:,0].sum(1),[.025,.975])
            else:
                e=event_metrics(v,thr,2,5); d={a:e[a] for a in('freezes','sensitivity','reachable_freezes','sensitivity_reachable','false_alarms_per_hour','precision')}; d['random_sens']=1-np.exp(-e['false_alarms_per_hour']*3/3600)
            rows.append(dict(set=k,who=tag,**d))
    print('\n',task,'seed 0'); print(pd.DataFrame(rows).round(3).to_string(index=False))
