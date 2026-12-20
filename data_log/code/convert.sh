cd /path/to/workdir/repo
Z="data/raw/contest/Competition Dataset.zip"
until [ -f "$Z" ]; do pgrep -f "download_data.py contest" >/dev/null || { [ -f "$Z" ] && break; echo "download process ended without a file"; tail -5 ../logs/dl_contest.log; exit 1; }; sleep 3; done
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
../venv/bin/python scripts/prepare_data.py --no-download && cd .. && venv/bin/python mine/stats.py
