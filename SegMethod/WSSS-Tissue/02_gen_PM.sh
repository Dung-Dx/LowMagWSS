#!/bin/bash
#SBATCH --job-name=wsss_stage_pm
#SBATCH --output=logs/wsss_stage_pm_%j.out
#SBATCH --error=logs/wsss_stage_pm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=mps:2
#SBATCH --time=24:00:00

REQUIRED_VRAM=8000

# ================= CONFIG =================
DATASET=luad
DATASETNAME=LUAD-HistoSeg
#DATASET=bcss
#DATASETNAME=BCSS-WSSS
Scale=40x
Resolution_Med=Raw 
dataroot=/mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/dataset/
dataroot_resolution=//mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/dataset/Resolution
dataroot_exp=${dataroot}/$Resolution_Med/$Scale/$DATASETNAME/
BASE=/mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/SegMethod/WSSS-Tissue
echo "Dataset: $DATASETNAME, Scale: $Scale, Resolution: $Resolution_Med"
checkpoint_dir=checkpoints_Resolution_${Resolution_Med}_${Scale}_${DATASETNAME}

# ================= SETUP ENV =================
module clear -f
module load slurm/slurm/24.11
source /datastore/uittogether/tools/miniconda3/etc/profile.d/conda.sh
conda activate wsss_tissue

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

# Kiểm tra checkpoint Stage 1 tồn tại
CKPT=${checkpoint_dir}/stage1_checkpoint_trained_on_${DATASET}.pth
if [ ! -f "$CKPT" ]; then
    echo "✗ Không tìm thấy checkpoint: $CKPT"
    echo "  Hãy chạy slurm_stage1.sh trước!"
    exit 1
fi

echo "▶ [Stage PM] Generating Pseudo Masks on $DATASETNAME"
echo "   Using checkpoint: $CKPT"
echo "   Start: $(date)"
export CUDA_VISIBLE_DEVICES=1
python -u 2_generate_PM.py \
    --dataroot $dataroot_exp \
    --dataset $DATASET \
    --weights $CKPT \
    --num_workers 8

EXIT_CODE=$?
echo "   End: $(date)"
echo "   Exit code: $EXIT_CODE"

if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ Stage PM DONE"
    echo "  Output:"
    ls -lh $dataroot_exp/train_PM/ 2>/dev/null || echo "  (train_PM not found)"
else
    echo "✗ Stage PM FAILED"
    exit 1
fi