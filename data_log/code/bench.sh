cd /path/to/workdir
while pgrep -f "mine/convert[.]sh|sensors_exp24[.]py|gait_signs_exp26[.]py|context_exp28[.]py" >/dev/null; do sleep 3; done
[ -f repo/data/processed/DATA_CARD.md ] || { echo "conversion did not finish"; exit 1; }
venv/bin/python mine/bench.py
