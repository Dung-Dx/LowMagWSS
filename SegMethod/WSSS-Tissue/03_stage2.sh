#!/bin/bash
#SBATCH --job-name=wsss_stage2
#SBATCH --output=logs/wsss_stage2_%j.out
#SBATCH --error=logs/wsss_stage2_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=mps:2
#SBATCH --time=48:00:00

REQUIRED_VRAM=10000

# ================= CONFIG =================
DATASET=luad
DATASETNAME=LUAD-HistoSeg
#DATASET=bcss
#DATASETNAME=BCSS-WSSS

BASE=/datastore/uittogether/LuuTru/Dungdm/Research/Conference/SegMethod/WSSS-Tissue

# ================= SETUP ENV =================
module clear -f
module load slurm/slurm/24.11
source /datastore/uittogether/tools/miniconda3/etc/profile.d/conda.sh
conda activate wsss_tissue

Scale=40x
Resolution_Med=Raw 
dataroot=/mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/dataset/
dataroot_resolution=//mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/dataset/Resolution
dataroot_exp=${dataroot}/$Resolution_Med/$Scale/$DATASETNAME/
BASE=/mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/SegMethod/WSSS-Tissue
echo "Dataset: $DATASETNAME, Scale: $Scale, Resolution: $Resolution_Med"
checkpoint_dir=checkpoints_Resolution_${Resolution_Med}_${Scale}_${DATASETNAME}

# ================= GPU CHECK =================
unset CUDA_VISIBLE_DEVICES
CHECK_OUT=$(/usr/local/bin/gpu_check.sh $REQUIRED_VRAM $SLURM_JOB_ID)
EXIT_CODE=$?
if [ $EXIT_CODE -eq 10 ]; then
    echo "$CHECK_OUT"
    exit 0
elif [ $EXIT_CODE -eq 11 ]; then
    echo "$CHECK_OUT"
    exit 1
fi
BEST_GPU=$CHECK_OUT
echo "Job $SLURM_JOB_ID duoc cap GPU ID: $BEST_GPU"

# ================= MPS SETUP =================
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-job$SLURM_JOB_ID
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log-job$SLURM_JOB_ID
rm -rf $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
export CUDA_VISIBLE_DEVICES=$BEST_GPU

# ================= RUN =================
cd $BASE

# Kiểm tra các file cần thiết
CKPT_S1=${checkpoint_dir}/stage1_checkpoint_trained_on_${DATASET}.pth
CKPT_DEEPLAB=init_weights/deeplab-resnet.pth.tar
PM_DIR=${dataroot_exp}/train_PM/PM_bn7

if [ ! -f "$CKPT_S1" ]; then
    echo "✗ Không tìm thấy: $CKPT_S1"
    echo "  Hãy chạy slurm_stage1.sh trước!"
    exit 1
fi
if [ ! -f "$CKPT_DEEPLAB" ]; then
    echo "✗ Không tìm thấy: $CKPT_DEEPLAB"
    exit 1
fi
if [ ! -d "$PM_DIR" ]; then
    echo "✗ Không tìm thấy pseudo masks: $PM_DIR"
    echo "  Hãy chạy slurm_stage_pm.sh trước!"
    exit 1
fi

echo "▶ [Stage 2] Training segmentation model on $DATASETNAME"
echo "   Start: $(date)"
export CUDA_VISIBLE_DEVICES=1

python -u 3_train_stage2.py \
    --dataset $DATASET \
    --dataroot $dataroot_exp \
    --savepath $checkpoint_dir/ \
    --epochs 30 \
    --Is_GM True \
    --resume $CKPT_DEEPLAB \
    --batch-size 20 \
    --workers 8 \
    --gpu-ids 0


#    --resume_stage1 $CKPT_S1 \

EXIT_CODE=$?
echo "   End: $(date)"
echo "   Exit code: $EXIT_CODE"

if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ Stage 2 DONE"
    echo "  Checkpoints:"
    ls -lh $checkpoint_dir/ 2>/dev/null || echo "  (checkpoints not found)"
else
    echo "✗ Stage 2 FAILED"
    exit 1
fi