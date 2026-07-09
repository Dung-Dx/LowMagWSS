#!/bin/bash

# ================= CONFIG =================
#DATASET=luad
#DATASETNAME=LUAD-HistoSeg
DATASET=bcss
DATASETNAME=BCSS-WSSS

Scale=10x
#Resolution_Med=Bilinear
Resolution_Med=Start_rl
dataroot=/mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/dataset/
dataroot_resolution=//mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/dataset/Resolution
dataroot_exp=${dataroot_resolution}/$Resolution_Med/$Scale/$DATASETNAME/
BASE=/mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/SegMethod/WSSS-Tissue
checkpoint_dir=checkpoints_Resolution_${Resolution_Med}_${Scale}_${DATASETNAME}
mkdir -p $checkpoint_dir

# ================= LOG SETUP =================
# Tên log dựa trên config: Resolution_Med + Scale + DATASETNAME
LOG_PREFIX=${Resolution_Med}_${Scale}_${DATASETNAME}
LOG_DIR=logs/${LOG_PREFIX}
mkdir -p $LOG_DIR

LOG_STAGE1=${LOG_DIR}/stage1.log
LOG_VISDOM=${LOG_DIR}/visdom.log
LOG_PM=${LOG_DIR}/stage_pm.log
LOG_STAGE2=${LOG_DIR}/stage2.log
LOG_PIPELINE=${LOG_DIR}/pipeline.log

echo "Dataset: $DATASETNAME, Scale: $Scale, Resolution: $Resolution_Med"
echo "Experiment Root: $dataroot_exp"
echo "Checkpoint Dir: $checkpoint_dir"
echo "Log Dir: $LOG_DIR"

# ================= SETUP ENV =================


export CUDA_VISIBLE_DEVICES=7

# ================= RUN =================
cd $BASE

{
echo "=============================================="
echo " WSSS-Tissue Full Pipeline: $DATASETNAME"
echo " Resolution: $Resolution_Med | Scale: $Scale"
echo " Start: $(date)"
echo "=============================================="

# ==========================================
# STAGE 1: Train classification model
# ==========================================
echo ""
echo "▶ [Stage 1] Training classification model..."
echo "   Log: $LOG_STAGE1"
echo "   Start: $(date)"

python -m visdom.server -port 8097 > $LOG_VISDOM 2>&1 &
VISDOM_PID=$!
sleep 8
echo "   Visdom started (PID=$VISDOM_PID)"

#python -u 1_train_stage1.py \
#    --dataset $DATASET \
#    --trainroot $dataroot_exp/train/ \
#    --testroot  $dataroot_exp/test/ \
#    --save_folder $checkpoint_dir/ \
#    --max_epoches 20 \
#    --batch_size 20 \
#    --num_workers 8 \
#    > $LOG_STAGE1 2>&1

EXIT_CODE=$?
kill $VISDOM_PID 2>/dev/null || true
echo "   End: $(date) | Exit: $EXIT_CODE"
echo "   → Xem log: tail -f $LOG_STAGE1"

if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ Stage 1 FAILED — xem lỗi tại: $LOG_STAGE1"
    echo "--- LAST 30 LINES OF LOG ---"
    tail -30 $LOG_STAGE1
    exit 1
fi
echo "✓ Stage 1 DONE → $checkpoint_dir/stage1_checkpoint_trained_on_${DATASET}.pth"

# ==========================================
# STAGE PM: Generate Pseudo Masks
# ==========================================
echo ""
echo "▶ [Stage PM] Generating Pseudo Masks..."
echo "   Log: $LOG_PM"
echo "   Start: $(date)"

CKPT_S1=${checkpoint_dir}/stage1_checkpoint_trained_on_${DATASET}.pth
if [ ! -f "$CKPT_S1" ]; then
    echo "✗ Không tìm thấy checkpoint: $CKPT_S1"
    exit 1
fi

#python -u 2_generate_PM.py \
#    --dataroot $dataroot_exp \
#    --dataset $DATASET \
#    --weights $CKPT_S1 \
#    --num_workers 8 \
#    > $LOG_PM 2>&1

EXIT_CODE=$?
echo "   End: $(date) | Exit: $EXIT_CODE"
echo "   → Xem log: tail -f $LOG_PM"

if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ Stage PM FAILED — xem lỗi tại: $LOG_PM"
    echo "--- LAST 30 LINES OF LOG ---"
    tail -30 $LOG_PM
    exit 1
fi
echo "✓ Stage PM DONE"
ls -lh $dataroot_exp/train_PM/ 2>/dev/null

# ==========================================
# STAGE 2: Train segmentation model
# ==========================================
echo ""
echo "▶ [Stage 2] Training segmentation model..."
echo "   Log: $LOG_STAGE2"
echo "   Start: $(date)"

CKPT_DEEPLAB=init_weights/deeplab-resnet.pth.tar
PM_DIR=${dataroot_exp}/train_PM/PM_bn7

if [ ! -f "$CKPT_DEEPLAB" ]; then
    echo "✗ Không tìm thấy: $CKPT_DEEPLAB"
    exit 1
fi
if [ ! -d "$PM_DIR" ]; then
    echo "✗ Không tìm thấy pseudo masks: $PM_DIR"
    exit 1
fi

python -u 3_train_stage2.py \
    --dataset $DATASET \
    --dataroot $dataroot_exp \
    --savepath $checkpoint_dir/ \
    --epochs 30 \
    --Is_GM True \
    --resume $CKPT_DEEPLAB \
    --batch-size 20 \
    --workers 8 \
    --gpu-ids 0 \
    > $LOG_STAGE2 2>&1

EXIT_CODE=$?
echo "   End: $(date) | Exit: $EXIT_CODE"
echo "   → Xem log: tail -f $LOG_STAGE2"

if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ Stage 2 FAILED — xem lỗi tại: $LOG_STAGE2"
    echo "--- LAST 30 LINES OF LOG ---"
    tail -30 $LOG_STAGE2
    exit 1
fi
echo "✓ Stage 2 DONE"
ls -lh $checkpoint_dir/ 2>/dev/null

echo ""
echo "=============================================="
echo " Pipeline COMPLETE: $(date)"
echo " Logs saved in: $LOG_DIR/"
echo "=============================================="

} 2>&1 | tee $LOG_PIPELINE