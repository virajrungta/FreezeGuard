cd /path/to/workdir
b(){ ls repo/outputs/detect_v1_s[012]/results.csv 2>/dev/null | wc -l | tr -d ' '; }
e(){ ls fix/outputs/detect_ep_s[012]/results.csv 2>/dev/null | wc -l | tr -d ' '; }
until [ "$(b)" = 3 ] && [ "$(e)" = 3 ]; do
  [ "$(b)" = 3 ] || pgrep -f "bash mine/pipeline[.]sh" >/dev/null || { echo "baseline training stopped at $(b) of 3"; exit 1; }
  [ "$(e)" = 3 ] || pgrep -f "detect_ep_s[0-2]" >/dev/null || { sleep 10; [ "$(e)" = 3 ] || pgrep -f "detect_ep_s[0-2]" >/dev/null || { echo "improved training stopped at $(e) of 3"; exit 1; }; }
  sleep 5
done
OMP_NUM_THREADS=2 venv/bin/python mine/compare.py
