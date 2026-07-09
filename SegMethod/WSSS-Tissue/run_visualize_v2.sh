#!/usr/bin/env bash
# ============================================================
# run_visualize_v2.sh
# ------------------------------------------------------------
# Wrapper to run visualize_predictions_v2.py.
# Output structure:
#   visualize_out_v2/<dataset>_<image_stem>/
#   ├── Raw/prediction.png
#   ├── 20x_bilinear/prediction.png
#   ├── 10x_bilinear/prediction.png
#   ├── 20x_start_rl/prediction.png
#   └── 10x_start_rl/prediction.png
# ============================================================

# ---- USER EDITS THESE LINES ----
DATASET="bcss"                                  # "luad" or "bcss"
IMAGE_NAME="TCGA-E2-A150-DX1_xmin42083_ymin62113_MPP-0.2500+208.png"            # filename in Raw/40x/<dataset>/test/img/

# ---- Optional knobs ----
OUTPUT_DIR="visualize_out_v2"
DEVICE="auto"                                   # auto | cuda | cpu
N_CLASS="4"
USE_GM="false"                                  # "true" to enable Gate Mechanism

# ============================================================
# Below this line: usually no need to edit.
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

if [[ "$DATASET" != "luad" && "$DATASET" != "bcss" ]]; then
    echo "[ERROR] DATASET must be 'luad' or 'bcss', got: $DATASET"
    exit 1
fi

ARGS=(
    --dataset "$DATASET"
    --image-name "$IMAGE_NAME"
    --output-dir "$OUTPUT_DIR"
    --device "$DEVICE"
    --n-class "$N_CLASS"
)

if [[ "$USE_GM" == "true" ]]; then
    ARGS+=(--is-gm)
fi

echo "============================================================"
echo "  Dataset    : $DATASET"
echo "  Image      : $IMAGE_NAME"
echo "  Output dir : $OUTPUT_DIR"
echo "  Device     : $DEVICE"
echo "  Gate Mech  : $USE_GM"
echo "============================================================"

python visualize_predictions_v2.py "${ARGS[@]}"
