#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
visualize_predictions_v2.py
===========================
Same as visualize_predictions.py, but with a different row order:

    Row 1: Original input
    Row 2: GT mask overlaid on the original input   (middle)
    Row 3: Stage-2 prediction                       (bottom)

Columns (5):
    Raw 40x | 20x Bilinear | 20x STAR-RL | 10x Bilinear | 10x STAR-RL

Example:
    python visualize_predictions_v2.py --dataset luad \
        --image-name 1004470-32696-30987.png
"""

import os
import sys
import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from torchvision import transforms

# ======================================================================
# 1.  DATA-ROOT PATHS
# ======================================================================
DATA_ROOT = ("/mmlab_students/storageStudents/nguyenvd/uit_medseg/"
             "Conference/dataset")

GT_IMG_DIR = {
    "luad": os.path.join(DATA_ROOT, "Raw/40x/LUAD-HistoSeg/test/img"),
    "bcss": os.path.join(DATA_ROOT, "Raw/40x/BCSS-WSSS/test/img"),
}


def to_mask_path(img_path):
    return img_path.replace("/img", "/mask")


def variant_img_dir(method_dir, scale, dataset_full):
    return os.path.join(
        DATA_ROOT, "Resolution", method_dir, scale, dataset_full, "test", "img"
    )


# ======================================================================
# 2.  PALETTES / CLASS NAMES
# ======================================================================
PALETTE_RGB = {
    "bcss": {
        0: (255,   0,   0),
        1: (  0, 255,   0),
        2: (  0,   0, 255),
        3: (153,   0, 255),
        4: (255, 255, 255),
    },
    "luad": {
        0: (205,  51,  51),
        1: (  0, 255,   0),
        2: ( 65, 105, 225),
        3: (255, 165,   0),
        4: (255, 255, 255),
    },
}

CLASS_NAMES = {
    "bcss": {0: "Tumor", 1: "Stroma", 2: "Lymphocyte", 3: "Necrosis",
             4: "Background"},
    "luad": {0: "TE", 1: "NEC", 2: "LYM", 3: "TAS", 4: "Background"},
}

DATASET_FULL_NAME = {"luad": "LUAD-HistoSeg", "bcss": "BCSS-WSSS"}


def palette_to_array(palette_dict):
    K = max(palette_dict.keys()) + 1
    arr = np.zeros((K, 3), dtype=np.uint8)
    for k, v in palette_dict.items():
        arr[k] = v
    return arr


# ======================================================================
# 3.  COLUMN SPEC
# ======================================================================
COL_SPECS = [
    {"label": "Raw 40x",      "ckpt_key": "raw_40x",
     "src": ("raw", None, None)},
    {"label": "Bilinear 20x→40x", "ckpt_key": "bilin_20x",
     "src": ("variant", "Bilinear", "20x")},
    {"label": "STAR-RL 20x→40x",  "ckpt_key": "start_20x",
     "src": ("variant", "Start_rl", "20x")},
    {"label": "Bilinear 10x→40x", "ckpt_key": "bilin_10x",
     "src": ("variant", "Bilinear", "10x")},
    {"label": "STAR-RL 10x→40x",  "ckpt_key": "start_10x",
     "src": ("variant", "Start_rl", "10x")},
]


def stage2_ckpt_name(dataset):
    return "stage2_checkpoint_trained_on_{}.pth".format(dataset)


def variant_ckpt_dir(ckpt_key, dataset_full):
    if ckpt_key == "raw_40x":
        return "checkpoints"
    mapping = {
        "bilin_10x": "checkpoints_Resolution_Bilinear_10x_{}".format(dataset_full),
        "start_10x": "checkpoints_Resolution_Start_rl_10x_{}".format(dataset_full),
        "bilin_20x": "checkpoints_Resolution_Bilinear_20x_{}".format(dataset_full),
        "start_20x": "checkpoints_Resolution_Start_rl_20x_{}".format(dataset_full),
    }
    return mapping[ckpt_key]


# ======================================================================
# 4.  PRE/POST PROCESSING
# ======================================================================
INPUT_SIZE = 224

_TO_TENSOR = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def preprocess_image(pil_img):
    return _TO_TENSOR(pil_img.convert("RGB")).unsqueeze(0)


def mask_to_rgb(mask_idx, palette_arr):
    h, w = mask_idx.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(palette_arr.shape[0]):
        out[mask_idx == c] = palette_arr[c]
    return out


def load_rgb(path, size=INPUT_SIZE):
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BICUBIC)
    return np.array(img)


def load_palette_mask(mask_path, size=INPUT_SIZE):
    m = Image.open(mask_path)
    m_p = m if m.mode == "P" else m.convert("P")
    if m_p.size != (size, size):
        m_p = m_p.resize((size, size), Image.NEAREST)
    indices = np.array(m_p, dtype=np.uint8)
    rgb = np.array(m_p.convert("RGB"))
    return indices, rgb


def blend_overlay(img_rgb, mask_idx, palette_dict, alpha):
    out = img_rgb.astype(np.float32).copy()
    for cls_id, color in palette_dict.items():
        if cls_id == 4:
            continue
        m = (mask_idx == cls_id)
        if not np.any(m):
            continue
        out[m] = out[m] * (1 - alpha) + np.array(color) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


# ======================================================================
# 5.  MODEL UTILITIES
# ======================================================================
def build_deeplab(num_classes, device):
    from network.deeplab import DeepLab
    model = DeepLab(num_classes=num_classes,
                    backbone="resnet",
                    output_stride=16,
                    sync_bn=False,
                    freeze_bn=False)
    return model.to(device).eval()


def load_state_dict_robust(model, ckpt_path, device):
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError("Checkpoint not found: {}".format(ckpt_path))
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        warnings.warn("[{}] missing keys: {}".format(
            os.path.basename(ckpt_path), len(missing)))
    if unexpected:
        warnings.warn("[{}] unexpected keys: {}".format(
            os.path.basename(ckpt_path), len(unexpected)))
    return model


def build_stage1_for_gm(dataset, base_dir, n_class, device):
    import importlib
    model_stage1 = getattr(
        importlib.import_module("network.resnet38_cls"), "Net_CAM"
    )(n_class=n_class)
    s1_path = os.path.join(base_dir, "checkpoints",
                           "stage1_checkpoint_trained_on_{}.pth".format(dataset))
    if not os.path.isfile(s1_path):
        warnings.warn("Missing {}, Gate Mechanism disabled.".format(s1_path))
        return None
    model_stage1.load_state_dict(torch.load(s1_path, map_location=device),
                                 strict=False)
    return model_stage1.to(device).eval()


def predict_one(model, pil_img, palette_arr, device, model_stage1=None):
    with torch.no_grad():
        x = preprocess_image(pil_img).to(device)
        logits = model(x)
        if model_stage1 is not None:
            _, y_cls = model_stage1.forward_cam(x)
            y_cls = y_cls.cpu()
            pred_cls = (y_cls > 0.1).float()
            logits = logits * pred_cls.unsqueeze(-1).unsqueeze(-1).to(device)
        pred = logits.argmax(dim=1).cpu().numpy()[0]
    return pred, mask_to_rgb(pred, palette_arr)


# ======================================================================
# 6.  FIGURE
# ======================================================================
def _style_axis(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.8)
        s.set_edgecolor("#e5e5e5")


def _draw_panel(ax, title, img, bold=False, title_pad=10):
    weight = "bold" if bold else "normal"
    if title is not None:
        ax.set_title(title, fontsize=14, fontweight=weight, pad=title_pad)
    if img is None:
        ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                transform=ax.transAxes, fontsize=14, color="gray")
        ax.set_facecolor("#f5f5f5")
    else:
        ax.imshow(img)
    _style_axis(ax)


def make_figure(sample_name, dataset, raw_inputs, gt_overlays,
                pred_rgbs, save_path, dpi=200):
    """
    Layout: 3 rows x 5 cols.
        Row 1: Original input        (top)
        Row 2: GT overlay            (middle)
        Row 3: Stage-2 prediction    (bottom)
    """
    n_col = len(COL_SPECS)
    fig, axes = plt.subplots(3, n_col, figsize=(4.0 * n_col, 12.5))
    fig.patch.set_facecolor("white")

    # Row 1: inputs (with column titles)
    for c, spec in enumerate(COL_SPECS):
        _draw_panel(axes[0, c], spec["label"], raw_inputs[c],
                    bold=True, title_pad=12)

    # Row 2: GT overlays (middle)
    for c in range(n_col):
        _draw_panel(axes[1, c], None, gt_overlays[c])

    # Row 3: predictions (bottom)
    for c in range(n_col):
        _draw_panel(axes[2, c], None, pred_rgbs[c])

    # Row labels on the leftmost column
    row_titles = ["Original", "GT overlay", "Prediction"]
    for r, t in enumerate(row_titles):
        axes[r, 0].set_ylabel(t, fontsize=15, fontweight="bold", labelpad=10)

    # Class-color legend
    palette_dict = PALETTE_RGB[dataset]
    cls_names = CLASS_NAMES[dataset]
    patches = []
    for cls_id in sorted(palette_dict.keys()):
        color = np.array(palette_dict[cls_id]) / 255.0
        patches.append(mpatches.Patch(
            facecolor=color, edgecolor="#333", linewidth=1.0,
            label=cls_names[cls_id]))
    fig.legend(handles=patches,
               loc="lower center",
               ncol=len(patches),
               bbox_to_anchor=(0.5, -0.005),
               fontsize=13, frameon=False,
               handlelength=1.3, handleheight=0.75,
               handletextpad=0.4, columnspacing=1.3)

    fig.suptitle("{}  -  {}".format(DATASET_FULL_NAME[dataset], sample_name),
                 fontsize=15, fontweight="bold")
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ======================================================================
# 7.  CORE PIPELINE
# ======================================================================
def resolve_image_path(dataset, spec, image_name):
    kind, method_dir, scale = spec["src"]
    if kind == "raw":
        return os.path.join(GT_IMG_DIR[dataset], image_name)
    if kind == "variant":
        return os.path.join(
            variant_img_dir(method_dir, scale, DATASET_FULL_NAME[dataset]),
            image_name,
        )
    raise ValueError("Unknown src kind: {}".format(kind))


def visualize_one(image_name, dataset, base_dir, output_dir,
                  device, n_class, alpha, is_gm=False, dpi=200):
    palette_dict = PALETTE_RGB[dataset]
    palette_arr = palette_to_array(palette_dict)
    dataset_full = DATASET_FULL_NAME[dataset]

    # ---- GT mask ----
    raw_img_path = os.path.join(GT_IMG_DIR[dataset], image_name)
    gt_mask_path = to_mask_path(raw_img_path)
    if not os.path.isfile(gt_mask_path):
        warnings.warn("GT mask not found: {}".format(gt_mask_path))
        gt_indices = None
    else:
        gt_indices, _ = load_palette_mask(gt_mask_path)

    # ---- Build model + (optional) stage1 ----
    print("[INFO] Building DeepLab ...")
    model = build_deeplab(num_classes=n_class, device=device)
    model_stage1 = None
    if is_gm:
        print("[INFO] Building stage-1 (Gate Mechanism) ...")
        model_stage1 = build_stage1_for_gm(dataset, base_dir, n_class, device)

    # ---- 5 columns ----
    raw_inputs, pred_rgbs, gt_overlays = [], [], []
    for spec in COL_SPECS:
        # 1) Load raw input
        img_path = resolve_image_path(dataset, spec, image_name)
        if not os.path.isfile(img_path):
            print("   [MISSING input] {}".format(img_path))
            raw_inputs.append(None)
            pred_rgbs.append(None)
            gt_overlays.append(None)
            continue
        rgb_arr = load_rgb(img_path)
        raw_inputs.append(rgb_arr)

        # 2) Inference with matching checkpoint
        ckpt_path = os.path.join(
            base_dir,
            variant_ckpt_dir(spec["ckpt_key"], dataset_full),
            stage2_ckpt_name(dataset),
        )
        if not os.path.isfile(ckpt_path):
            print("   [MISSING ckpt ] {}".format(ckpt_path))
            pred_rgbs.append(None)
        else:
            try:
                load_state_dict_robust(model, ckpt_path, device=device)
                pil = Image.fromarray(rgb_arr)
                _, pred_rgb = predict_one(model, pil, palette_arr,
                                          device=device,
                                          model_stage1=model_stage1)
                pred_rgbs.append(pred_rgb)
                print("   [OK] {:>12} -> {}".format(spec["label"],
                                                    os.path.basename(ckpt_path)))
            except Exception as e:
                warnings.warn("[{}] inference failed: {}".format(
                    spec["label"], e))
                pred_rgbs.append(None)

        # 3) GT overlay on the raw input
        if gt_indices is None:
            gt_overlays.append(None)
        else:
            gt_overlays.append(blend_overlay(rgb_arr, gt_indices,
                                             palette_dict, alpha))

    # ---- Save figure ----
    stem = os.path.splitext(os.path.basename(image_name))[0]
    save_path = os.path.join(output_dir, "{}_{}.png".format(dataset, stem))
    make_figure(sample_name=stem, dataset=dataset,
                raw_inputs=raw_inputs, gt_overlays=gt_overlays,
                pred_rgbs=pred_rgbs, save_path=save_path, dpi=dpi)
    print("[DONE] Saved -> {}".format(save_path))
    return save_path


# ======================================================================
# 8.  MAIN
# ======================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Visualize WSSS-Tissue stage-2 predictions for one image "
                    "(Original -> GT overlay -> Prediction rows).")
    parser.add_argument("--dataset", required=True, choices=["luad", "bcss"])
    parser.add_argument("--image-name", required=True,
                        help="Filename in Raw 40x test/img folder. "
                             "Same name is reused for every variant.")
    parser.add_argument("--base-dir", default=None,
                        help="WSSS-Tissue project root "
                             "(default: directory containing this script).")
    parser.add_argument("--output-dir", default="visualize_out")
    parser.add_argument("--n-class", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.28,
                        help="Alpha for GT overlay. Default 0.28.")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"])
    parser.add_argument("--is-gm", action="store_true",
                        help="Enable Gate Mechanism (needs stage1 ckpt).")
    args = parser.parse_args()

    base_dir = args.base_dir or os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, base_dir)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print("[INFO] Device  = {}".format(device))
    print("[INFO] Dataset = {} ({})".format(args.dataset,
                                            DATASET_FULL_NAME[args.dataset]))
    print("[INFO] Image   = {}".format(args.image_name))

    os.makedirs(args.output_dir, exist_ok=True)
    visualize_one(image_name=args.image_name,
                  dataset=args.dataset,
                  base_dir=base_dir,
                  output_dir=args.output_dir,
                  device=device,
                  n_class=args.n_class,
                  alpha=args.alpha,
                  is_gm=args.is_gm,
                  dpi=args.dpi)


if __name__ == "__main__":
    main()