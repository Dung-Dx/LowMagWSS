# LowMagWSS

Official implementation for **"Toward Efficient Weakly Supervised Semantic Segmentation Using Only Low-Magnification Histopathological Images"**.

This repository studies whether histopathology patches can be stored at lower magnification while still supporting weakly supervised semantic segmentation. Starting from 40× patches, the code simulates 20× and 10× storage, reconstructs the images back to 40×, and evaluates the reconstructed images with a weakly supervised tissue segmentation pipeline.

<p align="center">
  <img src="workflow.png" width="95%" alt="LowMagWSS workflow">
</p>

## Abstract
Whole-slide images (WSIs) provide rich tissue-level and cellular-level information, but storing and transmitting high-magnification pathology data is resource-intensive. Moreover, annotating WSIs at the pixel level is labor-intensive and time-consuming. Therefore, it is important to investigate whether low-magnification pathology images with limited annotations (i.e., image-level instead of pixel-level labels) can achieve performance comparable to high-magnification images. This paper presents a systematic benchmark study on weakly supervised histopathological image segmentation under different low-resolution storage settings. Starting from high-resolution image patches, we simulate lower-magnification inputs and reconstruct them to the original size using interpolation and deep learning-based reconstruction methods before applying the weakly-supervised segmentation pipeline. This framework enables a quantitative evaluation of how weakly supervised methods respond to different levels of resolution degradation. Experimental results show that reconstruction quality metrics alone are insufficient to predict downstream segmentation performance. In particular, the study identifies a critical degradation point where the localization of small-scale structures declines significantly. These findings provide practical guidance for designing efficient digital pathology storage systems while maintaining reliable automated analysis.
## Highlights

- Low-magnification storage simulation for 40× → 20× and 40× → 10× histopathology patches.
- Reconstruction baselines using **Bilinear Interpolation** and **STAR-RL**.
- Downstream evaluation with **WSSS-Tissue**, a weakly supervised semantic segmentation framework trained from patch-level/image-level labels.
- Experiments on **LUAD-HistoSeg** and **BCSS-WSSS**, each with four tissue classes. The datasets can be downloaded from the official [WSSS-Tissue repository](https://github.com/ChuHan89/WSSS-Tissue).

## Repository structure

```text
LowMagWSS/
├── workflow.png
├── dataset/
│   ├── Resize.py                 # Simulate 20× and 10× inputs from 40× patches
│   ├── similarity.py             # Compute PSNR / SSIM / FSIM / GMSD
│   ├── visualize_similarity.py   # Plot reconstruction quality metrics
│   └── visualize_figure3.py      # Build qualitative comparison figure
├── ResolutionMethod/
│   ├── Bilinear/
│   │   └── Bilinear.py           # Bilinear reconstruction baseline
│   └── STAR-RL-fixed/            # Patched STAR-RL code
│       ├── setup.sh
│       ├── run_all.sh
│       ├── run_test.sh
│       ├── PW/
│       └── spM_tpW/
└── SegMethod/
    └── WSSS-Tissue/              # Weakly supervised segmentation pipeline
        ├── 1_train_stage1.py     # Stage 1: classification
        ├── 2_generate_PM.py      # Stage PM: pseudo-mask generation
        ├── 3_train_stage2.py     # Stage 2: segmentation
        ├── 04_run_pipeline.sh
        ├── visualize_predictions_v3.py
        └── wsss_tissue_env.yml
```

## Experimental workflow

The full benchmark follows five steps:

1. Prepare the original 40× datasets.
2. Simulate low-magnification storage by resizing 40× patches to 20× and 10×.
3. Reconstruct low-magnification images back to 40× using Bilinear Interpolation or STAR-RL.
4. Train and evaluate WSSS-Tissue independently for each input setting.
5. Compute reconstruction metrics and visualize segmentation results.

The evaluated input settings are:

| Setting | Description |
|---|---|
| `Raw/40x` | Original 40× patches, used as the reference setting |
| `Resolution/Bilinear/20x` | 20× patches reconstructed to 40× by bilinear interpolation |
| `Resolution/Bilinear/10x` | 10× patches reconstructed to 40× by bilinear interpolation |
| `Resolution/Start_rl/20x` | 20× patches reconstructed to 40× by STAR-RL |
| `Resolution/Start_rl/10x` | 10× patches reconstructed to 40× by STAR-RL |

> **Note:** The folder name `Start_rl` is kept for compatibility with the current scripts, although it refers to STAR-RL.

## Data preparation

Organize the data as follows:

```text
/path/to/dataset/
├── Raw/
│   ├── 40x/
│   │   ├── LUAD-HistoSeg/
│   │   └── BCSS-WSSS/
│   ├── 20x/
│   │   ├── LUAD-HistoSeg/
│   │   └── BCSS-WSSS/
│   └── 10x/
│       ├── LUAD-HistoSeg/
│       └── BCSS-WSSS/
└── Resolution/
    ├── Bilinear/
    │   ├── 20x/
    │   └── 10x/
    └── Start_rl/
        ├── 20x/
        └── 10x/
```

Each dataset setting should follow the structure below:

```text
LUAD-HistoSeg/ or BCSS-WSSS/
├── train/
├── valid/
│   ├── img/
│   └── mask/
└── test/
    ├── img/
    └── mask/
```

The current code expects `valid/` for validation data. If your downloaded dataset uses `val/`, rename it to `valid/` or update the path in the dataset loader.

### Simulate 20× and 10× inputs

Edit the path variables in `dataset/Resize.py`, then run:

```bash
cd dataset
python Resize.py
```

By default, this script resizes 224×224 images to:

- 112×112 for the simulated 20× setting.
- 56×56 for the simulated 10× setting.

Validation and test masks are copied without resizing because evaluation is performed after the reconstructed images are restored to 224×224.

## Reconstruction methods

### Bilinear interpolation

Edit the source and output paths at the top of `ResolutionMethod/Bilinear/Bilinear.py`, then run:

```bash
python ResolutionMethod/Bilinear/Bilinear.py
```

This upsamples 20× and 10× images back to 224×224 and copies the validation/test masks unchanged.

### STAR-RL

The STAR-RL code in this repository is patched for Python 3.10 and PyTorch 2.1.2 with CUDA 12.1 wheels.

```bash
cd ResolutionMethod/STAR-RL-fixed
bash setup.sh
conda activate starrl
```

Prepare the HistoSR dataset for STAR-RL training. It can be downloaded from the official [STAR-RL repository](https://github.com/CUHK-AIM-Group/STAR-RL):

```text
$STAR_RL_DATA_ROOT/
├── bicubic/
│   ├── train/
│   │   ├── lr/
│   │   └── hr/
│   └── test/
│       ├── lr/
│       └── hr/
└── Anno/
    └── test.txt
```

Then export the data root:

```bash
export STAR_RL_DATA_ROOT=/path/to/HistoSR
```

Train the three STAR-RL stages:

```bash
GPU=0 ./run_all.sh
```

Run only selected stages if needed:

```bash
STAGES="pw"      GPU=0 ./run_all.sh
STAGES="spm"     GPU=0 ./run_all.sh
STAGES="tpm"     GPU=0 ./run_all.sh
STAGES="spm tpm" GPU=0 ./run_all.sh
```

Test a trained STAR-RL checkpoint:

```bash
GPU=0 ./run_test.sh <log_folder> best
```

STAR-RL checkpoints and outputs are created under `PW/logs/`, `spM_tpW/logs/`, and `spM_tpW/outputs/`.

## Weakly supervised segmentation with WSSS-Tissue

The segmentation code is under:

```bash
cd SegMethod/WSSS-Tissue
```

### Environment

```bash
conda env create -f wsss_tissue_env.yml
conda activate wsss_tissue
```

Install PyTorch separately according to your CUDA version. The original WSSS-Tissue code also requires the ResNet-38 ImageNet initialization and DeepLab initialization weights.

Create an `init_weights/` directory and place:

| File | Used by |
|---|---|
| `ilsvrc-cls_rna-a1_cls1000_ep-0001.params` | Stage 1 classification model |
| `deeplab-resnet.pth.tar` | Stage 2 segmentation model |

### Stage 1: classification

Example for BCSS-WSSS:

```bash
python 1_train_stage1.py \
    --dataset bcss \
    --trainroot /path/to/dataset/Raw/40x/BCSS-WSSS/train/ \
    --testroot  /path/to/dataset/Raw/40x/BCSS-WSSS/test/ \
    --save_folder checkpoints/ \
    --max_epoches 20 \
    --batch_size 20 \
    --num_workers 8
```

Output:

```text
checkpoints/stage1_checkpoint_trained_on_bcss.pth
```

### Stage PM: pseudo-mask generation

```bash
python 2_generate_PM.py \
    --dataset bcss \
    --dataroot /path/to/dataset/Raw/40x/BCSS-WSSS/ \
    --weights checkpoints/stage1_checkpoint_trained_on_bcss.pth \
    --num_workers 8
```

Output:

```text
/path/to/dataset/Raw/40x/BCSS-WSSS/train_PM/
├── PM_bn7/
├── PM_b5_2/
└── PM_b4_5/
```

All three pseudo-mask folders are required for Stage 2.

### Stage 2: segmentation

```bash
python 3_train_stage2.py \
    --dataset bcss \
    --dataroot /path/to/dataset/Raw/40x/BCSS-WSSS/ \
    --savepath checkpoints/ \
    --epochs 30 \
    --Is_GM True \
    --resume init_weights/deeplab-resnet.pth.tar \
    --batch-size 20 \
    --workers 8 \
    --gpu-ids 0
```

The script reports Pixel Accuracy, class-wise IoU, mIoU, and FwIoU on validation and test splits.

## Acknowledgements

This research was supported by the Scientific Research Support Fund of VNUHCM-University of Information Technology.

This repository builds on the following open-source research codebases:

- **WSSS-Tissue**: Multi-Layer Pseudo-Supervision for Histopathology Tissue Semantic Segmentation using Patch-level Classification Labels.
- **STAR-RL**: Spatial-temporal Hierarchical Reinforcement Learning for Interpretable Pathology Image Super-Resolution.

Please cite the original methods if you use those components.

## Citation

If you find this repository useful, please cite:

```bibtex
@INPROCEEDINGS{11685691,
  author={Do, Dung Minh and Huynh, Nhat-Thanh and Huynh, Duc Minh and Bui, Doanh C. and Nguyen, Khang},
  booktitle={2026 International Conference on Multimedia Analysis and Pattern Recognition (MAPR)}, 
  title={Toward Efficient Weakly Supervised Semantic Segmentation Using Only Low-Magnification Histopathological Images}, 
  year={2026},
  volume={},
  number={},
  pages={334-339},
  keywords={Biological tissues;Stars;Interpolation;Pathology;Labeling;Superresolution;Degradation;Strontium;Semantic segmentation;Location awareness;Weakly supervised segmentation;histopathology images;super-resolution;low-resolution storage},
  doi={10.1109/MAPR72750.2026.11685691}}

```

Also cite the upstream methods:

```bibtex
@article{HAN2022102487,
    title = {Multi-Layer Pseudo-Supervision for Histopathology Tissue Semantic Segmentation using Patch-level Classification Labels},
    journal = {Medical Image Analysis},
    pages = {102487},
    year = {2022},
    issn = {1361-8415},
    doi = {https://doi.org/10.1016/j.media.2022.102487},
    url = {https://www.sciencedirect.com/science/article/pii/S1361841522001347},
    author = {Chu Han and Jiatai Lin and Jinhai Mai and Yi Wang and Qingling Zhang and Bingchao Zhao and Xin Chen and Xipeng Pan and Zhenwei Shi and Zeyan Xu and Su    Yao and Lixu Yan and Huan Lin and Xiaomei Huang and Changhong Liang and Guoqiang Han and Zaiyi Liu}}

@article{chen2024star,
  title={STAR-RL: Spatial-temporal Hierarchical Reinforcement Learning for Interpretable Pathology Image Super-Resolution},
  author={Chen, Wenting and Liu, Jie and Chow, Tommy WS and Yuan, Yixuan},
  journal={IEEE Transactions on Medical Imaging},
  year={2024},
  publisher={IEEE}
}
```
