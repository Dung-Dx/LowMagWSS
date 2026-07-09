#!/usr/bin/env bash
# =============================================================================
# STAR-RL — Setup môi trường Python + PyTorch + dependencies
# Tương thích CUDA driver 12.2 (dùng PyTorch wheel cu121)
# =============================================================================
set -euo pipefail

# ---------- Cấu hình ----------
ENV_NAME="${ENV_NAME:-starrl}"
PYTHON_VER="${PYTHON_VER:-3.10}"
USE_CONDA="${USE_CONDA:-auto}"   # auto | yes | no

echo "=================================================="
echo "  STAR-RL setup"
echo "  Env name : $ENV_NAME"
echo "  Python   : $PYTHON_VER"
echo "=================================================="

# ---------- Phát hiện conda ----------
if [[ "$USE_CONDA" == "auto" ]]; then
    if command -v conda >/dev/null 2>&1; then
        USE_CONDA=yes
    else
        USE_CONDA=no
    fi
fi

# ---------- Tạo môi trường ----------
if [[ "$USE_CONDA" == "yes" ]]; then
    echo "[1/4] Tạo conda env '$ENV_NAME' (Python $PYTHON_VER)..."
    if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
        echo "    -> env đã tồn tại, bỏ qua bước create"
    else
        conda create -y -n "$ENV_NAME" "python=$PYTHON_VER"
    fi
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$ENV_NAME"
    PIP="python -m pip"
else
    echo "[1/4] Không có conda, dùng venv tại ./.venv-$ENV_NAME ..."
    if [[ ! -d ".venv-$ENV_NAME" ]]; then
        "python$PYTHON_VER" -m venv ".venv-$ENV_NAME" || python3 -m venv ".venv-$ENV_NAME"
    fi
    # shellcheck disable=SC1091
    source ".venv-$ENV_NAME/bin/activate"
    PIP="python -m pip"
fi

# ---------- Cài PyTorch ----------
echo "[2/4] Cài PyTorch 2.1.2 + torchvision 0.16.2 (CUDA 12.1 wheels)..."
$PIP install --upgrade pip
$PIP install \
    torch==2.1.2 torchvision==0.16.2 \
    --index-url https://download.pytorch.org/whl/cu121

# ---------- Cài các deps khác ----------
echo "[3/4] Cài dependencies từ requirements.txt..."
$PIP install -r requirements.txt

# ---------- Verify GPU ----------
echo "[4/4] Kiểm tra GPU..."
python - <<'PYEOF'
import torch, sys
print(f"  Python      : {sys.version.split()[0]}")
print(f"  PyTorch     : {torch.__version__}")
print(f"  CUDA build  : {torch.version.cuda}")
print(f"  cuDNN       : {torch.backends.cudnn.version()}")
print(f"  CUDA avail  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU count   : {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}       : {torch.cuda.get_device_name(i)}  cap={torch.cuda.get_device_capability(i)}")
    # Quick smoke test
    a = torch.randn(2, 3, device='cuda')
    b = a @ a.t()
    print(f"  Smoke test OK (matmul shape={tuple(b.shape)})")
else:
    print("  CẢNH BÁO: CUDA không khả dụng. Kiểm tra lại NVIDIA driver / cài đặt CUDA.")
    sys.exit(1)
PYEOF

# ---------- Verify import critical libs ----------
echo "    Kiểm tra import của các thư viện quan trọng..."
python - <<'PYEOF'
ok = True
for mod in ['cv2', 'PIL', 'tensorboardX', 'piq', 'skimage', 'scipy',
            'numpy', 'natsort', 'lmdb', 'tqdm']:
    try:
        __import__(mod)
        print(f"    [OK] {mod}")
    except Exception as e:
        ok = False
        print(f"    [FAIL] {mod}: {e}")
import sys
sys.exit(0 if ok else 1)
PYEOF

echo ""
echo "=================================================="
echo "  Setup HOÀN TẤT."
if [[ "$USE_CONDA" == "yes" ]]; then
    echo "  Activate: conda activate $ENV_NAME"
else
    echo "  Activate: source .venv-$ENV_NAME/bin/activate"
fi
echo "  Bước tiếp theo:"
echo "    1) Tải dataset HistoSR rồi đặt biến STAR_RL_DATA_ROOT"
echo "    2) Chạy ./run_all.sh để train tuần tự PW -> spM -> tpM"
echo "=================================================="
