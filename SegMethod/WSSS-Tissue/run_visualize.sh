#!/usr/bin/env bash
# ============================================================
# run_visualize.sh
# ------------------------------------------------------------
# Wrapper to run visualize_predictions_v2.py.
# Edit the two variables below, then:
#     bash run_visualize.sh
# ============================================================

# ---- USER EDITS THESE TWO LINES ----
DATASET="luad"                                  # "luad" or "bcss"
IMAGE_NAME="387709-17172-46984.png"            # filename in test/img/
#1004470-32696-30987.png: unique=[0, 2, 3, 4]
#1004470-36280-27403.png: unique=[0, 3, 4]
#1009800-15271-57373.png: unique=[0, 2, 3, 4]
#1009800-15943-53341.png: unique=[0, 3, 4]
#1009800-15943-57373.png: unique=[0, 2, 3, 4]
#TCGA-E2-A14N-DX1_xmin21383_ymin66838_MPP-0.2500+20.png  classes=[0, 1, 2, 3]
#     TCGA-E2-A14N-DX1_xmin21383_ymin66838_MPP-0.2500+30.png  classes=[0, 1, 2, 3]
#     TCGA-E2-A14N-DX1_xmin21383_ymin66838_MPP-0.2500+31.png  classes=[0, 1, 2, 3]
# ---- Optional knobs ----
OUTPUT_DIR="visualize_out"
ALPHA="0.28"
DPI="200"
DEVICE="auto"                                   # auto | cuda | cpu
N_CLASS="4"
USE_GM="false"                                  # "true" to enable Gate Mechanism

# ============================================================
# Below this line: usually no need to edit.
# ============================================================

# Resolve directory of this script so we can run from anywhere.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

# Validate dataset
if [[ "$DATASET" != "luad" && "$DATASET" != "bcss" ]]; then
    echo "[ERROR] DATASET must be 'luad' or 'bcss', got: $DATASET"
    exit 1
fi

# Build the argument list
ARGS=(
    --dataset "$DATASET"
    --image-name "$IMAGE_NAME"
    --output-dir "$OUTPUT_DIR"
    --alpha "$ALPHA"
    --dpi "$DPI"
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
echo "  Alpha      : $ALPHA"
echo "  DPI        : $DPI"
echo "  Device     : $DEVICE"
echo "  Gate Mech  : $USE_GM"
echo "============================================================"

python visualize_predictions.py "${ARGS[@]}"