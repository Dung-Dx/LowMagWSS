#!/usr/bin/env bash
# =============================================================================
# STAR-RL — Chạy tuần tự 3 stage huấn luyện: PW -> spM -> tpM
# Tự động phát hiện folder log mới nhất sau mỗi stage và truyền checkpoint
# vào stage kế tiếp qua biến môi trường.
# =============================================================================
set -euo pipefail

# ---------- Cấu hình ----------
: "${STAR_RL_DATA_ROOT:?LỖI: cần đặt biến STAR_RL_DATA_ROOT (ví dụ: export STAR_RL_DATA_ROOT=/data/HistoSR)}"
GPU="${GPU:-7}"
STAGES="${STAGES:-pw spm tpm}"   # vd: STAGES="pw" để chỉ chạy PW

# --- Tránh "OSError: [Errno 24] Too many open files" trong DataLoader workers ---
# Nâng giới hạn fd lên cao nhất mà user được phép. Python cũng có patch tương tự
# trong các file train/test, đây là layer phòng hờ ở shell.
if ulimit -Hn >/dev/null 2>&1; then
    HARD_LIMIT="$(ulimit -Hn)"
    if [[ "$HARD_LIMIT" != "unlimited" ]]; then
        TARGET=$(( HARD_LIMIT < 65536 ? HARD_LIMIT : 65536 ))
        ulimit -n "$TARGET" 2>/dev/null || true
    else
        ulimit -n 65536 2>/dev/null || true
    fi
fi
echo "[info] file descriptor soft limit: $(ulimit -n)"

ROOT="$(cd "$(dirname "$0")" && pwd)"

echo "=================================================="
echo "  STAR-RL training pipeline"
echo "  ROOT             : $ROOT"
echo "  STAR_RL_DATA_ROOT: $STAR_RL_DATA_ROOT"
echo "  GPU              : $GPU"
echo "  STAGES           : $STAGES"
echo "=================================================="

# Hàm lấy folder log mới nhất theo mtime
latest_log_dir () {
    local base="$1"
    [[ -d "$base" ]] || return 1
    # log dir có dạng month_day_h_m, lấy bằng mtime
    find "$base" -mindepth 1 -maxdepth 1 -type d | xargs -I{} stat -c '%Y {}' {} 2>/dev/null \
        | sort -n | tail -1 | awk '{print $2}'
}

# ---------- Stage 1: PW (Patch Worker) ----------
if [[ " $STAGES " == *" pw "* ]]; then
    echo ""
    echo ">>> [1/3] Training PW (Patch Worker)"
    cd "$ROOT/PW"
    mkdir -p outputs logs
    LOG_FILE="./outputs/log_patch_worker_T_8_gamma_1.txt"
    echo "    log file : $LOG_FILE"
    CUDA_VISIBLE_DEVICES="$GPU" python3 train.py --gpu 0 --dataset HistoSR 2>&1 | tee "$LOG_FILE"
    cd "$ROOT"
fi

# Tìm best_agent2.pth của PW vừa train
PW_LOG_DIR="$(latest_log_dir "$ROOT/PW/logs" || true)"
PW_CKPT=""
if [[ -n "$PW_LOG_DIR" && -f "$PW_LOG_DIR/models/best_agent2.pth" ]]; then
    PW_CKPT="$PW_LOG_DIR/models/best_agent2.pth"
    echo ""
    echo "    -> PW checkpoint chọn được: $PW_CKPT"
fi

# ---------- Stage 2: spM ----------
if [[ " $STAGES " == *" spm "* ]]; then
    echo ""
    echo ">>> [2/3] Training spM (spatial Manager) + PW"
    if [[ -z "$PW_CKPT" ]]; then
        echo "LỖI: không tìm thấy PW checkpoint best_agent2.pth. Hãy chạy stage 'pw' trước." >&2
        exit 1
    fi
    cd "$ROOT/spM_tpW"
    mkdir -p outputs logs
    # truyền checkpoint qua env var (đã được patch trong config.py)
    export STAR_RL_RESUME_PW="$PW_CKPT"
    echo "    STAR_RL_RESUME_PW = $STAR_RL_RESUME_PW"
    CUDA_VISIBLE_DEVICES="$GPU" python3 train_spM.py \
        --gpu 0 --dataset HistoSR \
        --output_name "outputs/log_spM_$(date +%Y%m%d_%H%M).txt"
    cd "$ROOT"
fi

# Tìm best_old_agent2 và best_agent1 từ spM stage vừa train
SPM_LOG_DIR="$(latest_log_dir "$ROOT/spM_tpW/logs" || true)"
SPM_PW_CKPT=""; SPM_AGENT1_CKPT=""
if [[ -n "$SPM_LOG_DIR" ]]; then
    [[ -f "$SPM_LOG_DIR/models/best_old_agent2.pth" ]] && SPM_PW_CKPT="$SPM_LOG_DIR/models/best_old_agent2.pth"
    [[ -f "$SPM_LOG_DIR/models/best_agent1.pth"     ]] && SPM_AGENT1_CKPT="$SPM_LOG_DIR/models/best_agent1.pth"
    echo ""
    echo "    -> spM old PW ckpt : ${SPM_PW_CKPT:-<missing>}"
    echo "    -> spM agent1 ckpt : ${SPM_AGENT1_CKPT:-<missing>}"
fi

# ---------- Stage 3: tpM ----------
if [[ " $STAGES " == *" tpm "* ]]; then
    echo ""
    echo ">>> [3/3] Training tpM (temporal Manager) + spM + PW"
    if [[ -z "$SPM_PW_CKPT" || -z "$SPM_AGENT1_CKPT" ]]; then
        echo "LỖI: không tìm thấy checkpoint từ stage spM. Chạy stage 'spm' trước." >&2
        exit 1
    fi
    cd "$ROOT/spM_tpW"
    mkdir -p outputs logs
    export STAR_RL_RESUME_PW="$SPM_PW_CKPT"
    export STAR_RL_RESUME_SPM="$SPM_AGENT1_CKPT"
    echo "    STAR_RL_RESUME_PW  = $STAR_RL_RESUME_PW"
    echo "    STAR_RL_RESUME_SPM = $STAR_RL_RESUME_SPM"
    CUDA_VISIBLE_DEVICES="$GPU" python3 train_tpM.py \
        --gpu 0 --dataset HistoSR \
        --output_name "outputs/log_tpM_$(date +%Y%m%d_%H%M).txt"
    cd "$ROOT"
fi

echo ""
echo "=================================================="
echo "  Pipeline hoàn tất."
echo "  - Log dir PW    : ${PW_LOG_DIR:-<not run>}"
echo "  - Log dir spM   : ${SPM_LOG_DIR:-<not run>}"
echo "  - Log dir tpM   : $(latest_log_dir "$ROOT/spM_tpW/logs" || echo "<not run>")"
echo "=================================================="
