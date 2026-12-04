#!/bin/bash
# build data -> stage 1 (12 layers) -> stage 2 (6 layers, distilled) ->
# calibrate -> prune -> export -> bundle -> evaluate
#
#   bash scripts/run_all.sh configs/minilm6_distil.yaml     (from training/)
#   bash scripts/run_all.sh configs/smoke6_distil.yaml      (smoke run)
#
# CONFIG is the stage 2 config; its `stage1` key names the stage 1 config.
# Logs to runs/<name>/run.log (tail -f it); writes runs/<name>/DONE or
# runs/<name>/FAILED as its last act. Safe to rerun: finished stages are
# skipped, data sources already streamed are not streamed again and
# training resumes from runs/<stage>/ckpt/last.ckpt.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?usage: run_all.sh CONFIG}
PY=${PYTHON:-}
for p in .venv/bin/python /workspace/venv/bin/python; do
  [ -n "$PY" ] || { [ -x "$p" ] && PY=$p; } || true
done
PY=${PY:-$(command -v python3)}

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -z "${HF_HOME:-}" ]; then
  if [ -d /workspace/.hf_home ]; then HF_HOME=/workspace/.hf_home
  else HF_HOME=$PWD/.hf; fi
fi
export HF_HOME TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

cfg() { "$PY" -c "import sys; from pygarble_training import load_config
c = load_config(sys.argv[1])
for k in sys.argv[2].split('.'): c = c.get(k, '') if isinstance(c, dict) else ''
print(c)" "$1" "$2"; }
NAME=$(cfg "$CFG" name)
DATA=$(cfg "$CFG" data.dir)
BENCH=$(cfg "$CFG" benchmark_dir)
CFG1=$(cfg "$CFG" stage1)
RUN=runs/$NAME
mkdir -p "$RUN"
rm -f "$RUN/DONE" "$RUN/FAILED"
exec > >(tee -a "$RUN/run.log") 2>&1

STAGE=setup
finish() {
  status=$?
  if [ $status -eq 0 ]; then
    echo "== $(date -u +%FT%TZ) all stages done"
    touch "$RUN/DONE"
  else
    echo "== $(date -u +%FT%TZ) FAILED in stage $STAGE (exit $status)"
    touch "$RUN/FAILED"
  fi
}
trap finish EXIT
say() { echo "== $(date -u +%FT%TZ) $*"; }
stage() {  # stage NAME MARKER COMMAND...
  STAGE=$1
  if [ -e "$2" ]; then say "$1: done before, skipped"; return; fi
  say "$1"
  shift 2
  "$@"
}

say "config $CFG (stage 1: ${CFG1:-none}), python $PY, run $RUN"
if [ ! -d "$BENCH" ] || [ -z "$(find "$BENCH" -type f | head -1)" ]; then
  echo "benchmark texts missing: $BENCH must hold the benchmark files" \
       "(build_data excludes them from training)"
  exit 1
fi
BENCH_FILES=()
while IFS= read -r f; do BENCH_FILES+=("$f"); done < <(find "$BENCH" -type f | sort)

stage data "$DATA/DONE" "$PY" -m pygarble_training.build_data "$CFG" \
  --exclude-texts "${BENCH_FILES[@]}"
if [ -n "$CFG1" ]; then
  NAME1=$(cfg "$CFG1" name)
  stage train_stage1 "runs/$NAME1/train.done" \
    "$PY" -m pygarble_training.train "$CFG1" --resume last
fi
stage train "$RUN/train.done" "$PY" -m pygarble_training.train "$CFG" \
  --resume last
stage calibrate "$RUN/hf_best/temperature.json" \
  "$PY" -m pygarble_training.calibrate "$CFG"
stage prune "$RUN/pruned/prune.json" "$PY" -m pygarble_training.prune "$CFG"
stage export "$RUN/onnx/export.json" "$PY" -m pygarble_training.export "$CFG"
stage bundle "$RUN/bundle/pygarble_neural.json" \
  "$PY" -m pygarble_training.bundle "$CFG"
EVAL_ARGS=()
if [ "$(cfg "$CFG" evaluate.benchmark)" = "True" ]; then
  EVAL_ARGS=(--benchmark-dir "$BENCH")
fi
stage evaluate "$RUN/report.json" \
  "$PY" -m pygarble_training.evaluate "$CFG" "${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"}"
STAGE=end
