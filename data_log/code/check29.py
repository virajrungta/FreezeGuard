# would any person in experiment 29 hit the blank-total bug? (no training; untrained net is enough to count freezes)
import sys,json; from pathlib import Path; sys.path[:0]=['.','scripts']
import personal_gentle_exp29 as P
from freezeguard.datasets import load
from freezeguard.windows import recordings_from
from freezeguard.train import score_windows
from freezeguard.metrics import detection_event_metrics
from freezeguard.models import build_model
d=Path('data/processed'); sp=json.load(open('../repo/outputs/detect_v1_s0/results.json'))['split']; m=build_model('my_cnn').eval()
s,r=load('contest',d); keep=set(sp['val'])|set(sp['test']); r=r[(r.dataset!='contest_notype')&r.subject_id.isin(keep)]; s=s[s.recording_id.isin(set(r.recording_id))]
for name,recs in (('contest',recordings_from(s,r)),('fogstar',recordings_from(*load('fogstar',d))),('daphnet',recordings_from(*load('daphnet',d)))):
    by={}
    for x in recs: by.setdefault(x.subject_id,[]).append(x)
    used=bad=0
    for p,rs in by.items():
        a,b=P.split_person(rs)
        if a and b and P.n_freezes(a) and P.n_freezes(b):
            used+=1; bad+=detection_event_metrics(score_windows(m,b,P.SPEC,'cpu'),.5)['freezes']==0
    print(name,'people used',used,'affected',bad,flush=True)
