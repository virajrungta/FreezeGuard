cd /path/to/workdir
while pgrep -f "mine/bench[.]sh" >/dev/null; do sleep 3; done
best=$(venv/bin/python - <<'P'
import re
r=[(int(e),d,w) for d,w,e in re.findall(r'^(cpu|mps) workers=(\d) .*est epoch \(391 steps\) (\d+)s',open('logs/bench.log').read(),re.M)]
if len(r)==6: print(*min(r)[1:])
P
)
[ -n "$best" ] || { echo "speed test incomplete, not training"; tail -5 logs/bench.log; exit 1; }
echo "fastest: $best"; cat logs/bench.log
set -- $best
bash mine/train_all.sh $1 $2 "0 1 2" || exit 1
for f in logs/train_*.log; do echo "== $f"; tail -11 $f; done
bash mine/score_all.sh "0 1 2"; r=$?
for n in trade_predict trade_predict_fi trade_tiny trade_detect trade_detect_fi exp17 exp18 exp19 exp20 exp21 exp22 exp23; do echo "=== $n"; tail -45 logs/$n.log; done
exit $r
