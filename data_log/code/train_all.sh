# usage: train_all.sh <device> <workers> "<seeds>"   (sequential: every run shares one processor/GPU)
set -u
cd /path/to/workdir/repo
export FG_DEVICE=$1 PYTHONUNBUFFERED=1; W=$2; PY=../venv/bin/python; fail=0
run(){ out=$1; shift; [ -f outputs/$out/results.csv ] && return 0
  $PY -m freezeguard.train --out outputs/$out --split-seed 0 --workers $W --epochs 15 --patience 5 --weight-decay 0.01 --max-fa-per-hour 80 "$@" > ../logs/train_$out.log 2>&1 || { echo "FAILED $out"; tail -5 ../logs/train_$out.log; fail=1; }; }
for s in $3; do
  run predict_v1_s$s --model my_cnn --task predict --augment strong --seed $s
  run detect_v1_s$s  --model my_cnn --task detect --win-s 2 --augment domain --seed $s
  run predict_tiny_s$s --model tinyfognet --task predict --augment strong --seed $s
done
exit $fail
