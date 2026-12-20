cd /path/to/workdir
n(){ ls repo/outputs/detect_v1_s[012]/results.csv repo/outputs/predict_v1_s[012]/results.csv 2>/dev/null | wc -l | tr -d ' '; }
until [ "$(n)" = 6 ]; do pgrep -f "bash mine/pipeline[.]sh" >/dev/null || break; sleep 5; done
echo "main model runs finished: $(n) of 6"; cat logs/bench.log; grep -v "recordings converted" logs/convert.log | tail -75
venv/bin/python - <<'P'
import pandas as pd, json, glob
for t in ('detect','predict'):
    fs=sorted(glob.glob(f'repo/outputs/{t}_v1_s?/results.csv'))
    if not fs: print(t,'no results'); continue
    d=pd.concat([pd.read_csv(f).assign(seed=f.split('_s')[-1][0]) for f in fs])
    print('\n==',t,'per seed'); print(d[d.method=='my_cnn'].drop(columns='method').round(3).to_string(index=False))
    print('--',t,'mean over seeds'); print(d.groupby(['set','method']).mean(numeric_only=True).round(3).to_string())
    for f in fs:
        c=json.load(open(f.replace('.csv','.json'))); print(f.split('/')[2],'best epoch',c['best_epoch'],'of',len(c['history']),'threshold',round(c['threshold'],3))
        for r in c['results']: print('  ',r['set'],{k:round(v,3) for k,v in r['model_events'].items() if k in('precision','long_within_2s','long_freezes','false_alarms_per_hour')})
P
[ "$(n)" = 6 ]
