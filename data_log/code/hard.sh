cd /path/to/workdir/fix
export FG_DEVICE=mps PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
for s in 0 1 2; do ../venv/bin/python -m freezeguard.train --out outputs/detect_hard_s$s --split-seed 0 --workers 0 --epochs 15 --patience 5 --weight-decay 0.01 --max-fa-per-hour 80 --model my_cnn --task detect --win-s 2 --augment domain --seed $s --sampling episode --hard-negatives 3 > logs/detect_hard_s$s.log 2>&1 || { echo "FAILED seed $s"; tail -5 logs/detect_hard_s$s.log; exit 1; }; done
cd .. && venv/bin/python - <<'P'
import sys; sys.path.insert(0,'/path/to/workdir/mine')
from compare import *
s,r=load('contest',DATA); r=r[r.dataset!='contest_notype']; s=s[s.recording_id.isin(set(r.recording_id))]
val=set(json.loads((B/'fix/outputs/detect_hard_s0/results.json').read_text())['split']['val']); r=r[r.subject_id.isin(val)]; s=s[s.recording_id.isin(set(r.recording_id))]; c=recordings_from(s,r); rows=[]
for tag,n in (('fair sampling','detect_ep'),('fair + hard negatives','detect_hard')):
    st=[score_windows(net(B/f'fix/outputs/{n}_s{i}'),c,SPEC,'cpu') for i in range(3)]
    for kind,g in (('single',st),('3 blended',[blend(st)])):
        for b in (20,40,80):
            rows.append(dict(budget=b,system=tag+', '+kind,**pd.DataFrame([summary(x,pick(x,b,3.)['threshold'],3.) for x in g]).mean().to_dict()))
d=pd.DataFrame(rows).sort_values(['budget','system']); d.to_csv(B/'fix/outputs/hard_validation.csv',index=False); print('VALIDATION ONLY, 3 s quiet period'); print(d.round(3).to_string(index=False))
P
