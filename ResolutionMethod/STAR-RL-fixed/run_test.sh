#!/usr/bin/env bash
# =============================================================================
# STAR-RL — Test mode: chạy inference trên bộ test với checkpoint có sẵn.
# Cách dùng:
#   STAR_RL_DATA_ROOT=/data/HistoSR ./run_test.sh <log_folder_name> [episodes]
# Trong đó <log_folder_name> là tên folder dưới spM_tpW/logs/
# (vd: 2_15_18_8) chứa thư mục models/.
# =============================================================================
set -euo pipefail

: "${STAR_RL_DATA_ROOT:?LỖI: cần đặt biến STAR_RL_DATA_ROOT}"
GPU="${GPU:-0}"

# Nâng fd limit (xem run_all.sh để biết lý do)
if ulimit -Hn >/dev/null 2>&1; then
    HARD_LIMIT="$(ulimit -Hn)"
    if [[ "$HARD_LIMIT" != "unlimited" ]]; then
        TARGET=$(( HARD_LIMIT < 65536 ? HARD_LIMIT : 65536 ))
        ulimit -n "$TARGET" 2>/dev/null || true
    else
        ulimit -n 65536 2>/dev/null || true
    fi
fi

MODEL_NAME="${1:-}"
EPISODES="${2:-best}"

if [[ -z "$MODEL_NAME" ]]; then
    echo "Sử dụng: $0 <log_folder_name> [episodes_or_'best']" >&2
    echo "Ví dụ : $0 2_15_18_8 13000" >&2
    exit 1
fi

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/spM_tpW"

if [[ ! -d "logs/$MODEL_NAME/models" ]]; then
    echo "LỖI: không thấy logs/$MODEL_NAME/models/" >&2
    exit 1
fi

echo "=================================================="
echo "  STAR-RL test"
echo "  model   : $MODEL_NAME"
echo "  episode : $EPISODES"
echo "=================================================="

CUDA_VISIBLE_DEVICES="$GPU" python3 test_tpM.py \
    --dataset HistoSR --gpu 0 \
    --model_name "$MODEL_NAME" --episodes "$EPISODES" \
    --episode_len_patch_test 25 --episode_len_test 1 \
    --use_discriminator --disc_th 0.01 --cut_edge --save_images
