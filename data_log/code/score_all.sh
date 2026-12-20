# usage: score_all.sh "<seeds>"   Independent scorers, at most 3 at once to stay inside 16 GB of memory.
cd /path/to/workdir/repo
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1; PY=../venv/bin/python; P=(); D=(); T=()
for s in $1; do P+=(outputs/predict_v1_s$s); D+=(outputs/detect_v1_s$s); T+=(outputs/predict_tiny_s$s); done
DD="--data data/processed"
job(){ n=$1; shift; "$@" > ../logs/$n.log 2>&1 || { echo "FAILED $n"; tail -5 ../logs/$n.log; touch ../logs/score.failed; }; }
rm -f ../logs/score.failed
( job trade_predict $PY scripts/alarm_tradeoff.py $DD --model my_cnn --runs ${P[@]} --out outputs/trade_predict.csv
  job trade_predict_fi $PY scripts/alarm_tradeoff.py $DD --model my_cnn --freeze-index --runs ${P[0]} --out outputs/trade_predict_fi.csv
  job trade_tiny $PY scripts/alarm_tradeoff.py $DD --model tinyfognet --runs ${T[@]} --out outputs/trade_tiny.csv
  job exp22 $PY scripts/int8_exp22.py $DD --runs ${D[@]} --out outputs/exp22 ) &
( job trade_detect $PY scripts/alarm_tradeoff.py $DD --model my_cnn --runs ${D[@]} --out outputs/trade_detect.csv
  job trade_detect_fi $PY scripts/alarm_tradeoff.py $DD --model my_cnn --freeze-index --runs ${D[0]} --out outputs/trade_detect_fi.csv
  job smooth $PY ../mine/smooth.py ${D[@]}
  job exp18 $PY scripts/detector_transfer_exp18.py $DD --runs ${D[@]} --out outputs/exp18
  job exp21 $PY scripts/explain_exp21.py $DD --runs ${D[@]} --out outputs/exp21 ) &
( job exp17 $PY scripts/refreeze_exp17.py $DD --predict-runs ${P[@]} --detect-runs ${D[@]} --out outputs/exp17
  job exp20 $PY scripts/refreeze_gap_exp20.py $DD --predict-runs ${P[@]} --detect-runs ${D[@]} --out outputs/exp20
  job exp23 $PY scripts/risk30_exp23.py $DD --runs ${D[@]} --out outputs/exp23
  job exp19 $PY scripts/personal_exp19.py $DD --predict-runs ${P[@]} --detect-runs ${D[@]} --out outputs/exp19 ) &
wait; [ ! -f ../logs/score.failed ]
