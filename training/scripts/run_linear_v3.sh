#!/bin/bash
# Linear v3: corpus (corpus.py) -> out-of-core fit (linear_v3.py) ->
# evaluate -> v1/v2/v3 comparison.
#
#   PYTHON=/path/to/python bash scripts/run_linear_v3.sh configs/linear_v3.yaml
#
# Needs a finished data build (data.dir/DONE: validation set, store, real
# positives) and the benchmark files under benchmark_dir (passed to the
# exclusion filter only). Logs to runs/<name>/run.log; writes
# runs/<name>/DONE or runs/<name>/FAILED as its last act. CPU only; the
# process counts are in the config (corpus.workers, linear.workers).
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?usage: run_linear_v3.sh CONFIG}
PY=${PYTHON:-$(command -v python3)}
# NUMPY_MADVISE_HUGEPAGE=0: no transparent huge pages for the large
# temporary arrays (direct compaction cost most of the CPU time on a
# loaded box)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONUNBUFFERED=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 NUMPY_MADVISE_HUGEPAGE=0
unset HF_TOKEN

cfg() { "$PY" -c "import sys; from pygarble_training import load_config
c = load_config(sys.argv[1])
for k in sys.argv[2].split('.'): c = c.get(k, '') if isinstance(c, dict) else ''
print(c)" "$1" "$2"; }
NAME=$(cfg "$CFG" name)
DATA=$(cfg "$CFG" data.dir)
BENCH=$(cfg "$CFG" benchmark_dir)
TOKENS=$(cfg "$CFG" train.standalone.tokens)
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
[ -e "$TOKENS" ] || cp runs/linear_v2/standalone_tokens.json "$TOKENS"
mapfile -t FILES < <(find -L "$BENCH" -type f | sort)
[ ${#FILES[@]} -gt 0 ] || { echo "no benchmark files in $BENCH"; exit 1; }
echo "== $(date -u +%FT%TZ) corpus"
"$PY" -m pygarble_training.corpus "$CFG" --exclude-texts "${FILES[@]}"
echo "== $(date -u +%FT%TZ) fit"
"$PY" -m pygarble_training.linear_v3 "$CFG"
echo "== $(date -u +%FT%TZ) evaluate"
"$PY" -m pygarble_training.evaluate "$CFG"
echo "== $(date -u +%FT%TZ) compare"
"$PY" -m pygarble_training.linear_v3 "$CFG" --compare
