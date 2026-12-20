cd /path/to/workdir/fix
export FG_DEVICE=mps PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
../venv/bin/python -m freezeguard.train --out outputs/detect_fast_s$1 --split-seed 0 --workers 0 --epochs 15 --patience 5 --weight-decay 0.01 --max-fa-per-hour 80 --model my_cnn --task detect --win-s 2 --augment domain --seed $1 --sampling episode --tail-s 0.5 > logs/detect_fast_s$1.log 2>&1 || { echo "FAILED seed $1"; tail -5 logs/detect_fast_s$1.log; exit 1; }
