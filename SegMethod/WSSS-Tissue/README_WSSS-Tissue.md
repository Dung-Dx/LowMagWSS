# WSSS-Tissue

Weakly-supervised semantic segmentation for histopathology tissue images, using image-level labels only.

Three stages: train a classification model → generate pseudo masks from its CAMs → train a segmentation model on those pseudo masks.

Supported datasets: **LUAD-HistoSeg** (`luad`) and **BCSS-WSSS** (`bcss`), both with 4 classes.

## Setup

```bash
conda env create -f wsss_tissue_env.yml
conda activate wsss_tissue
```

The env file does not include PyTorch — install it separately to match your CUDA version. `mxnet` is required only to convert the ImageNet init weights, and `visdom` only if you run `1_train_stage1_base.py`.

## Data

Unpack datasets under `datasets/`:

```
datasets/BCSS-WSSS/          # or LUAD-HistoSeg/
├── train/                   # images only, labels are in the filenames
├── val/
│   ├── img/
│   └── mask/
└── test/
    ├── img/
    └── mask/
```

Image-level labels are parsed from the filename, from the part inside `[ ]`:

- **LUAD-HistoSeg**: `name+index[a b c d].png`
- **BCSS-WSSS**: `patientID_x_y[abcd].png`

## Init weights

Put both files in `init_weights/`:

| File | Used by |
|---|---|
| `ilsvrc-cls_rna-a1_cls1000_ep-0001.params` | Stage 1 (ResNet-38 ImageNet weights) |
| `deeplab-resnet.pth.tar` | Stage 2 (DeepLab init) |

## Pipeline

| Stage | Script | Needs | Produces |
|---|---|---|---|
| 1 | `1_train_stage1.py` | ResNet-38 init weights | `stage1_checkpoint_trained_on_<dataset>.pth` |
| PM | `2_generate_PM.py` | stage 1 checkpoint | `train_PM/PM_bn7`, `PM_b5_2`, `PM_b4_5` |
| 2 | `3_train_stage2.py` | pseudo masks + DeepLab init | segmentation checkpoint in `savepath` |

Run all three at once with `04_run_pipeline.sh` (edit the config block at the top first: `DATASET`, `DATASETNAME`, `dataroot`, `BASE`, `CUDA_VISIBLE_DEVICES`).

## Stage 1 — classification

```bash
python 1_train_stage1.py \
    --dataset bcss \
    --trainroot datasets/BCSS-WSSS/train/ \
    --testroot  datasets/BCSS-WSSS/test/ \
    --save_folder checkpoints/ \
    --max_epoches 20 \
    --batch_size 20 \
    --num_workers 8
```

Or: `bash 01_stage1.sh`

Output: `checkpoints/stage1_checkpoint_trained_on_bcss.pth`

## Stage PM — pseudo masks

Needs the stage 1 checkpoint.

```bash
python 2_generate_PM.py \
    --dataset bcss \
    --dataroot datasets/BCSS-WSSS/ \
    --weights checkpoints/stage1_checkpoint_trained_on_bcss.pth \
    --num_workers 8
```

Or: `bash 02_gen_PM.sh`

Output: `datasets/BCSS-WSSS/train_PM/{PM_bn7, PM_b5_2, PM_b4_5}/`

All three folders are used by stage 2 — don't skip any.

## Stage 2 — segmentation

Needs the pseudo masks and `init_weights/deeplab-resnet.pth.tar`.

```bash
python 3_train_stage2.py \
    --dataset bcss \
    --dataroot datasets/BCSS-WSSS/ \
    --savepath checkpoints/ \
    --epochs 30 \
    --Is_GM True \
    --resume init_weights/deeplab-resnet.pth.tar \
    --batch-size 20 \
    --workers 8 \
    --gpu-ids 0
```

Or: `bash 03_stage2.sh`

`--Is_GM True` enables the gate mechanism at test time. Validation and test run each epoch and report Pixel Accuracy, mIoU, and per-class IoU.

## Visualization

```bash
python visualize_predictions_v3.py \
    --dataset bcss \
    --image-name <filename in test/img/> \
    --output-dir visualize_out_v2

# or random samples
python visualize_predictions_v3.py --dataset bcss --num-random 10
```

Add `--is-gm` to enable the gate mechanism. Wrapper: `bash run_visualize_v2.sh` (edit `DATASET` and `IMAGE_NAME` inside).

## Notes

- The shell scripts contain absolute paths and SLURM directives from the original cluster. Edit `dataroot`, `BASE`, and `CUDA_VISIBLE_DEVICES` before running, or call the Python scripts directly.
- `04_run_pipeline.sh` has stage 1 and stage PM commented out — uncomment them to run the full pipeline from scratch.
- Both datasets use `--n_class 4`.
- Stage 2 fails immediately if `train_PM/PM_bn7` or the DeepLab init weights are missing. Run the stages in order.
