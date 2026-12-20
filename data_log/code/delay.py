import sys; sys.path.insert(0,'/path/to/workdir/mine')
from compare import *
from freezeguard.metrics import alarms_from_scores
s,r=load('contest',DATA); r=r[r.dataset!='contest_notype']; s=s[s.recording_id.isin(set(r.recording_id))]
sp=json.loads((B/'repo/outputs/detect_v1_s0/results.json').read_text())['split']; r=r[r.subject_id.isin(sp['val'])]; s=s[s.recording_id.isin(set(r.recording_id))]; c=recordings_from(s,r)
P={'base s0':B/'repo/outputs/detect_v1_s0',**{f'fair s{i}':B/f'fix/outputs/detect_ep_s{i}' for i in range(3)}}; rows=[]
for n,p in P.items():
    st=score_windows(net(p),c,SPEC,'cpu'); thr=pick(st,BUD)['threshold']; m=summary(st,thr); blocked=0; tot=0; w={1:0,2:0,3:0,5:0}; already=0
    for q in st:
        al=alarms_from_scores(q['times_s'],q['scores'],q['valid'],thr,5.)
        for o in q['all_onsets_s']:
            tot+=1
            for k in w: w[k]+=bool(((al>=o)&(al<=o+k)).any())
            hit=((al>=o)&(al<=o+2)).any(); z=(q['times_s']>=o)&(q['times_s']<=o+2)&q['valid']&(q['scores']>=thr)
            already+=bool(((al<o)&(al>o-5)).any()) and not hit; blocked+=bool(z.any()) and not hit
    rows.append(dict(model=n,auroc=m['auroc'],threshold=thr,fa_per_h=m['fa_per_h'],**{f'caught_{k}s':v/tot for k,v in w.items()},long_2s=m['long_caught_2s'],missed_because_buzzed_under_5s_before=already/tot,score_high_but_silenced=blocked/tot))
print(pd.DataFrame(rows).round(3).to_string(index=False))
