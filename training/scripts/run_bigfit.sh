#!/bin/bash
# Out-of-core fits on the large clean corpus (bigfit.py) -> evaluate:
# the subword classifier (configs/subword.yaml) or n-gram v3
# (configs/linear_v3.yaml).
#
#   PYTHON=/path/to/python bash scripts/run_bigfit.sh configs/subword.yaml
#
# Needs a finished data build (data.dir/DONE). Logs to runs/<name>/run.log;
# writes runs/<name>/DONE or runs/<name>/FAILED as its last act. CPU only;
# about THREADS (default 4) processes at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?usage: run_linear.sh CONFIG}
PY=${PYTHON:-$(command -v python3)}
THREADS=${THREADS:-4}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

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
"$PY" -m pygarble_training.bigfit "$CFG" --set "bigfit.workers=$THREADS" ${EXTRA:-}
echo "== $(date -u +%FT%TZ) evaluate"
"$PY" -m pygarble_training.evaluate "$CFG"
