#!/bin/bash
#SBATCH --job-name=wsss_stage1
#SBATCH --output=logs/wsss_stage1_%j.out
#SBATCH --error=logs/wsss_stage1_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=72:00:00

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
# ================= SETUP ENV =================
module clear -f
module load slurm/slurm/24.11
conda activate wsss_tissue_new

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
checkpoint_dir=checkpoints_Resolution_${Resolution_Med}_${Scale}_${DATASETNAME}
# ================= RUN =================
cd $BASE
mkdir -p logs checkpoints
mkdir -p logs $checkpoint_dir

echo "▶ [Stage 1] Training classification model on $DATASETNAME"
echo "   Start: $(date)"

# Visdom cần chạy trước Stage 1
python -m visdom.server -port 8097 > logs/visdom_${SLURM_JOB_ID}.log 2>&1 &
VISDOM_PID=$!
sleep 8
echo "   Visdom started (PID=$VISDOM_PID)"
export CUDA_VISIBLE_DEVICES=6

python -u 1_train_stage1.py \
    --dataset $DATASET \
    --trainroot $dataroot_exp/train/ \
    --testroot  $dataroot_exp/test/ \
    --save_folder $checkpoint_dir/ \
    --max_epoches 20 \
    --batch_size 20 \
    --num_workers 8 2>&1 | tee -a log_01_train.txt

#    --trainroot datasets/$DATASETNAME/train/ \
#    --testroot  datasets/$DATASETNAME/test/ \

EXIT_CODE=$?
kill $VISDOM_PID 2>/dev/null || true

echo "   End: $(date)"
echo "   Exit code: $EXIT_CODE"

if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ Stage 1 DONE → $checkpoint_dir/stage1_checkpoint_trained_on_${DATASET}.pth"
else
    echo "✗ Stage 1 FAILED"
    exit 1
fi