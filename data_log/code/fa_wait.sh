cd /path/to/workdir
n(){ ls repo/outputs/detect_v1_s[012]/results.csv 2>/dev/null | wc -l | tr -d ' '; }
until [ "$(n)" = 3 ]; do pgrep -f "bash mine/pipeline[.]sh" >/dev/null || break; sleep 5; done
[ "$(n)" = 3 ] || { echo "only $(n) of 3 detector runs finished; pipeline stopped"; exit 1; }
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
echo "--- self-test (untrained model, numbers meaningless)"; venv/bin/python mine/false_alarms.py --smoke || exit 1
echo "--- real analysis"; venv/bin/python mine/false_alarms.py
