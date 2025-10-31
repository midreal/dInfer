#!/usr/bin/env bash
set -euo pipefail

# 默认参数（可通过环境变量或命令行覆盖）
MODEL_PATH=${MODEL_PATH:-/dev/shm/models/LLaDA-MoE-7B-A1B-Instruct-fused}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
DATASET=${DATASET:-}
OUT_DIR=${OUT_DIR:-/tmp/dinfer_benchmark}
GEN_LEN=${GEN_LEN:-1024}
BLOCK_LEN=${BLOCK_LEN:-64}
THRESHOLD=${THRESHOLD:-0.85}
CONFIG=${CONFIG:-10}           # 见脚本内 config 映射
CACHE=${CACHE:-dual}
PARALLEL_DECODING=${PARALLEL_DECODING:-threshold}
USE_TP=${USE_TP:-true}

usage() {
  echo "Usage: DATASET=/path/to/dataset.jsonl ./run_benchmark_dataset.sh [options]"
  echo "Env overrides: MODEL_PATH, GPUS, DATASET, OUT_DIR, GEN_LEN, BLOCK_LEN, THRESHOLD, CONFIG, CACHE, PARALLEL_DECODING, USE_TP"
}

if [[ -z "${DATASET}" ]]; then
  echo "[Error] DATASET 未设置。"; usage; exit 1;
fi

mkdir -p "${OUT_DIR}"

# 提示配置信息
echo "Model:      ${MODEL_PATH}"
echo "GPUs:       ${GPUS}"
echo "Dataset:    ${DATASET}"
echo "Out dir:    ${OUT_DIR}"
echo "Gen len:    ${GEN_LEN}"
echo "Block len:  ${BLOCK_LEN}"
echo "Threshold:  ${THRESHOLD}"
echo "Config:     ${CONFIG}"
echo "Cache:      ${CACHE}"
echo "Decoding:   ${PARALLEL_DECODING}"
echo "Use TP:     ${USE_TP}"

# 运行（benchmark_dataset.py 内部会根据 --config 重写部分参数；此处仍显式传入便于追踪）
python benchmarks/benchmark_dataset.py \
  --model_name "${MODEL_PATH}" \
  --dataset "${DATASET}" \
  --gpu "${GPUS}" \
  --gen_len ${GEN_LEN} \
  --block_length ${BLOCK_LEN} \
  --threshold ${THRESHOLD} \
  --cache "${CACHE}" \
  --parallel_decoding "${PARALLEL_DECODING}" \
  --use_tp \
  --output_dir "${OUT_DIR}" \
  --config ${CONFIG}

