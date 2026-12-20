"""Does smoothing the detector's scores cut false alarms? Thresholds AND the choice of rule come from
contest-validation people only; test sets are only reported."""
import sys, json, numpy as np, pandas as pd, torch
from pathlib import Path
R=Path('/path/to/workdir/repo'); sys.path.insert(0,str(R))
from freezeguard.datasets import load
from freezeguard.metrics import detection_event_metrics, pick_detection_threshold
from freezeguard.models import build_model
from freezeguard.train import score_windows
from freezeguard.windows import WindowSpec, recordings_from
def roll(x,k,how): return getattr(pd.Series(x).rolling(k,min_periods=1),how)().to_numpy()   # causal: past scores only
RULES={'as_is':lambda x:x,'2_in_a_row':lambda x:roll(x,2,'min'),'3_in_a_row':lambda x:roll(x,3,'min'),'mean_of_2':lambda x:roll(x,2,'mean'),'mean_of_3':lambda x:roll(x,3,'mean')}
def evaluate_rules(streams,budgets):
    rows=[]
    for rule,f in RULES.items():
        st={k:[{**s,'scores':f(s['scores'])} for s in v] for k,v in streams.items()}
        for b in budgets:
            thr=pick_detection_threshold(st['val'],b)['threshold']
            for k,v in st.items():
                m=detection_event_metrics(v,thr)
                rows.append(dict(rule=rule,budget=b,set=k,within_2s=m['within_2s'],long_within_2s=m['long_within_2s'],fa_per_h=m['false_alarms_per_hour'],precision=m['precision'],delay=m['median_delay_s']))
    return rows
def main(runs):
    s,r=load('contest',R/'data/processed'); r=r[r.dataset!='contest_notype']; s=s[s.recording_id.isin(set(r.recording_id))]
    contest=recordings_from(s,r); del s
    ext={n:recordings_from(*load(n,R/'data/processed')) for n in ('fogstar','daphnet')}; out=[]
    for run in runs:
        res=json.loads((R/run/'results.json').read_text()); spec=WindowSpec(win_s=res['config']['win_s'])
        m=build_model('my_cnn'); m.load_state_dict(torch.load(R/run/'model.pt',map_location='cpu'))
        sets={k:[x for x in contest if x.subject_id in set(v)] for k,v in res['split'].items() if k!='train'}; sets.update(ext)
        out+=[{**q,'run':run} for q in evaluate_rules({k:score_windows(m,v,spec,'cpu') for k,v in sets.items()},(20,40,80))]
    d=pd.DataFrame(out); d.to_csv(R/'outputs/smooth.csv',index=False)
    print(d.groupby(['budget','set','rule']).mean(numeric_only=True).round(3).to_string())
if __name__=='__main__':
    if sys.argv[1]=='--smoke':
        x=recordings_from(*load('fogstar',R/'data/processed'))
        torch.manual_seed(0); st=score_windows(build_model('my_cnn'),x,WindowSpec(win_s=2.),'cpu')
        print(pd.DataFrame(evaluate_rules({'val':st[:50],'t':st[50:]},(80,))).round(3).to_string())
    else: main(sys.argv[1:])
