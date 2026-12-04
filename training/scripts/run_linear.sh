#!/bin/bash
# The linear n-gram classifier: features + fits (linear.py) -> evaluate.
#
#   PYTHON=/path/to/python bash scripts/run_linear.sh configs/linear.yaml
#
# Needs a finished data build (data.dir/DONE). Logs to runs/<name>/run.log;
# writes runs/<name>/DONE or runs/<name>/FAILED as its last act. CPU only;
# at most THREADS (default 8) threads or processes at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?usage: run_linear.sh CONFIG}
PY=${PYTHON:-$(command -v python3)}
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS \
  MKL_NUM_THREADS=$THREADS PYTHONUNBUFFERED=1

cfg() { "$PY" -c "import sys; from pygarble_training import load_config
c = load_config(sys.argv[1])
for k in sys.argv[2].split('.'): c = c.get(k, '') if isinstance(c, dict) else ''
print(c)" "$1" "$2"; }
NAME=$(cfg "$CFG" name)
DATA=$(cfg "$CFG" data.dir)
RUN=runs/$NAME
mkdir -p "$RUN"
rm -f "$RUN/DONE" "$RUN/FAILED"
exec > >(tee -a "$RUN/run.log") 2>&1

finish() {
  status=$?
  if [ $status -eq 0 ]; then
    echo "== $(date -u +%FT%TZ) done"
    touch "$RUN/DONE"
  else
    echo "== $(date -u +%FT%TZ) FAILED (exit $status)"
    touch "$RUN/FAILED"
  fi
}
trap finish EXIT

echo "== $(date -u +%FT%TZ) config $CFG, python $PY, run $RUN"
[ -e "$DATA/DONE" ] || { echo "no finished data build in $DATA"; exit 1; }
"$PY" -m pygarble_training.linear "$CFG" --set "linear.workers=$THREADS"
echo "== $(date -u +%FT%TZ) evaluate"
"$PY" -m pygarble_training.evaluate "$CFG"
