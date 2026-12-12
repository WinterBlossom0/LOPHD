#!/bin/bash
set -euo pipefail
# Lightning persists the job home under lit:///jobs/<job-name>/ after shutdown.
out="$HOME"
if [ -f "$PWD/.lightning-job-artifacts" ]; then out="$PWD"; fi
echo "Job output directory $out"
cd "$(mktemp -d)"
bundle="${LOPHD_BUNDLE:-/teamspace/uploads/lophd-validation.tgz}"
if [ -n "${LOPHD_SHA256:-}" ]; then
  echo "$LOPHD_SHA256  $bundle" | sha256sum -c -
fi
tar -xzf "$bundle"
extra=()
schedule=(--window "${LOPHD_WINDOW:-8}" --levels "${LOPHD_LEVELS:-10}")
progress="w${LOPHD_WINDOW:-8}"
expected=15
if [ "${LOPHD_GRPO:-0}" = 1 ]; then
  schedule=(--grpo)
  progress=grpo
  expected=5
fi
# On-policy distillation from the finished GRPO teachers shipped in the bundle.
if [ "${LOPHD_OPD:-0}" = 1 ]; then
  schedule=()
  progress=opd
  expected=10
fi
seeds=(1 2 3 4 5)
pilot=()
if [ "${LOPHD_PILOT:-0}" = 1 ]; then
  seeds=(1)
  pilot=(--pilot)
  expected=$((expected / 5))
fi
if [ "${LOPHD_SPOT:-0}" = 1 ]; then
  mkdir -p "$out/$progress-progress"
  if [ -n "${LOPHD_RESTORE:-}" ]; then
    echo "$LOPHD_RESTORE_SHA256  $LOPHD_RESTORE" | sha256sum -c -
    if [ ! -f "$out/$progress-progress/.restored" ]; then
      tar xzf "$LOPHD_RESTORE" -C "$out/$progress-progress" --strip-components=1 results
      touch "$out/$progress-progress/.restored"
    fi
  fi
  ln -s "$out/$progress-progress" results
  extra+=(--recover)
else
  mkdir results
fi
echo ready > "$out/validation.ready"
test -s "$out/validation.ready"
finish() {
  if [ -n "${monitor:-}" ]; then kill "$monitor" || true; fi
  tar chzf "$out/validation.tgz" results
  sha256sum "$out/validation.tgz"
}
trap finish EXIT
nvidia-smi --query-gpu=name,memory.total --format=csv
# The study used the Lightning Studio CUDA build. The local lock is for CPU analysis.
python -c 'import torch; print("Studio torch", torch.__version__, "original study used 2.14.0+cu130")'
python -m pip install --disable-pip-version-check -q --target ./deps transformers==5.14.1 huggingface-hub==1.27.0 pyarrow==25.0.0 psutil tabulate numpy==2.4.6
python -m pip install --disable-pip-version-check -q --target ./deps --no-deps peft==0.20.0 accelerate==1.14.0
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw --format=csv,noheader,nounits -l 1 >>results/gpu.csv &
monitor=$!
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/src:$PWD/deps" HF_DATASETS_CACHE="$PWD/data"
if [ "${LOPHD_FULL:-0}" = 1 ]; then
  model=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3-0.6B-Base", revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd", allow_patterns=["*.json", "*.safetensors", "merges.txt"]))')
  tasks=(arc gsm8k)
  if [ "${LOPHD_SVAMP:-0}" = 1 ]; then tasks+=(svamp); fi
  for task in "${tasks[@]}"; do
    plan=("${schedule[@]}")
    if [ "${LOPHD_OPD:-0}" = 1 ]; then plan=(--opd "$PWD/teachers/$task"); fi
    python -u -m lophd.train "results/$task" --model "$model" --task "$task" "${plan[@]}" --seeds "${seeds[@]}" --microbatch 2 "${pilot[@]}" "${extra[@]}" | tee -a results/timing.log
    test "$(find "results/$task" -name '*.jsonl' | wc -l)" -eq "$expected"
    # Preserve finished datasets if spot capacity is reclaimed mid-job.
    if [ "${LOPHD_SPOT:-0}" = 1 ]; then
      # Snapshot live telemetry before creating the per-dataset archive.
      snapshot=$(mktemp -d)
      mkdir "$snapshot/results"
      cp results/gpu.csv "$snapshot/results/gpu.csv"
      awk -v task="$task" '($1=="START" && $3==task) || ($1=="FINISH" && index($3,"results/" task "/")==1)' results/timing.log >"$snapshot/results/timing.log"
      tar czf "$out/$task.tgz" "results/$task" -C "$snapshot" results/gpu.csv results/timing.log
      sha256sum "$out/$task.tgz"
    fi
  done
else
  python -u scripts/validate.py
fi
