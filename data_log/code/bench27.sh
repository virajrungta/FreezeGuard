cd /path/to/workdir; export OMP_NUM_THREADS=2
go(){ n=$1; shift; rm -f mine/ready_*; p=(); for a in "$@"; do venv/bin/python -W ignore mine/bench27.py "${a%%:*}" "${a##*:}" $n & p+=($!); done; for q in "${p[@]}"; do wait $q || { echo "timing run failed"; kill "${p[@]}" 2>/dev/null; exit 1; }; done; rm -f mine/ready_*; }
echo "one at a time"; go 1 one:cnn4,cnngru16,tf16
echo "two at once"; go 2 two_a:tf16 two_b:tf16
echo "three at once"; go 3 three_a:tf16 three_b:tf16 three_c:tf16
memory_pressure | tail -1
