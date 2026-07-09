#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
visualize_predictions_v2_random.py
==================================

Export predictions into folders.

Supports:
1. Inference one image:
    python visualize_predictions_v2_random.py \
        --dataset luad \
        --image-name 1004470-32696-30987.png \
        --output-dir visualize_out_v2

2. Randomly inference N images:
    python visualize_predictions_v2_random.py \
        --dataset luad \
        --num-random 100 \
        --seed 42 \
        --output-dir visualize_out_v2

For each image, the output structure will be:

    <output_dir>/<dataset>_<image_stem>/
    ├── Raw/
    │   └── prediction.png
    ├── 20x_bilinear/
    │   └── prediction.png
    ├── 10x_bilinear/
    │   └── prediction.png
    ├── 20x_start_rl/
    │   └── prediction.png
    └── 10x_start_rl/
        └── prediction.png
"""

import os
import sys
import argparse
import warnings
import random

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


# ======================================================================
# 1. DATA-ROOT PATHS
# ======================================================================
DATA_ROOT = ("/mmlab_students/storageStudents/nguyenvd/uit_medseg/"
             "Conference/dataset")

GT_IMG_DIR = {
    "luad": os.path.join(DATA_ROOT, "Raw/40x/LUAD-HistoSeg/test/img"),
    "bcss": os.path.join(DATA_ROOT, "Raw/40x/BCSS-WSSS/test/img"),
}

DATASET_FULL_NAME = {
    "luad": "LUAD-HistoSeg",
    "bcss": "BCSS-WSSS",
}


def variant_img_dir(method_dir, scale, dataset_full):
    return os.path.join(
        DATA_ROOT, "Resolution", method_dir, scale, dataset_full, "test", "img"
    )


# ======================================================================
# 2. PALETTES / CLASS NAMES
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


def palette_to_array(palette_dict):
    k = max(palette_dict.keys()) + 1
    arr = np.zeros((k, 3), dtype=np.uint8)
    for cls_id, color in palette_dict.items():
        arr[cls_id] = color
    return arr


# ======================================================================
# 3. OUTPUT / VARIANT SPEC
# ======================================================================
# Order follows the requested folder order:
# Raw, 20x bilinear, 10x bilinear, 20x start rl, 10x start rl.
PRED_SPECS = [
    {
        "folder": "Raw",
        "label": "Raw 40x",
        "ckpt_key": "raw_40x",
        "src": ("raw", None, None),
    },
    {
        "folder": "20x_bilinear",
        "label": "Bilinear 20x→40x",
        "ckpt_key": "bilin_20x",
        "src": ("variant", "Bilinear", "20x"),
    },
    {
        "folder": "10x_bilinear",
        "label": "Bilinear 10x→40x",
        "ckpt_key": "bilin_10x",
        "src": ("variant", "Bilinear", "10x"),
    },
    {
        "folder": "20x_start_rl",
        "label": "STAR-RL 20x→40x",
        "ckpt_key": "start_20x",
        "src": ("variant", "Start_rl", "20x"),
    },
    {
        "folder": "10x_start_rl",
        "label": "STAR-RL 10x→40x",
        "ckpt_key": "start_10x",
        "src": ("variant", "Start_rl", "10x"),
    },
]


def stage2_ckpt_name(dataset):
    return "stage2_checkpoint_trained_on_{}.pth".format(dataset)


def variant_ckpt_dir(ckpt_key, dataset_full):
    if ckpt_key == "raw_40x":
        return "checkpoints"

    mapping = {
        "bilin_10x": "checkpoints_Resolution_Bilinear_10x_{}".format(dataset_full),
        "bilin_20x": "checkpoints_Resolution_Bilinear_20x_{}".format(dataset_full),
        "start_10x": "checkpoints_Resolution_Start_rl_10x_{}".format(dataset_full),
        "start_20x": "checkpoints_Resolution_Start_rl_20x_{}".format(dataset_full),
    }
    return mapping[ckpt_key]


# ======================================================================
# 4. PRE/POST PROCESSING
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
    for cls_id in range(palette_arr.shape[0]):
        out[mask_idx == cls_id] = palette_arr[cls_id]
    return out


def load_rgb(path, size=INPUT_SIZE):
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BICUBIC)
    return np.array(img)


# ======================================================================
# 5. MODEL UTILITIES
# ======================================================================
def build_deeplab(num_classes, device):
    from network.deeplab import DeepLab

    model = DeepLab(
        num_classes=num_classes,
        backbone="resnet",
        output_stride=16,
        sync_bn=False,
        freeze_bn=False,
    )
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

    s1_path = os.path.join(
        base_dir,
        "checkpoints",
        "stage1_checkpoint_trained_on_{}.pth".format(dataset),
    )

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
# 6. PATH RESOLUTION + EXPORT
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


def safe_stem(image_name):
    return os.path.splitext(os.path.basename(image_name))[0]


def save_prediction(pred_rgb, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    Image.fromarray(pred_rgb).save(save_path)


def visualize_one(image_name, dataset, base_dir, output_dir,
                  device, n_class, is_gm=False):
    palette_arr = palette_to_array(PALETTE_RGB[dataset])
    dataset_full = DATASET_FULL_NAME[dataset]
    stem = safe_stem(image_name)

    # One image has one parent folder, and inside it are 5 method folders.
    image_out_dir = os.path.join(output_dir, stem)
    os.makedirs(image_out_dir, exist_ok=True)

    print("[INFO] Building DeepLab ...")
    model = build_deeplab(num_classes=n_class, device=device)

    model_stage1 = None
    if is_gm:
        print("[INFO] Building stage-1 (Gate Mechanism) ...")
        model_stage1 = build_stage1_for_gm(dataset, base_dir, n_class, device)

    saved_paths = []

    for spec in PRED_SPECS:
        img_path = resolve_image_path(dataset, spec, image_name)
        ckpt_path = os.path.join(
            base_dir,
            variant_ckpt_dir(spec["ckpt_key"], dataset_full),
            stage2_ckpt_name(dataset),
        )

        print("------------------------------------------------------------")
        print("[VARIANT] {}".format(spec["label"]))
        print("[INPUT]   {}".format(img_path))
        print("[CKPT]    {}".format(ckpt_path))

        if not os.path.isfile(img_path):
            print("[SKIP] Missing input: {}".format(img_path))
            continue

        if not os.path.isfile(ckpt_path):
            print("[SKIP] Missing checkpoint: {}".format(ckpt_path))
            continue

        try:
            rgb_arr = load_rgb(img_path)
            load_state_dict_robust(model, ckpt_path, device=device)

            pil_img = Image.fromarray(rgb_arr)
            _, pred_rgb = predict_one(
                model,
                pil_img,
                palette_arr,
                device=device,
                model_stage1=model_stage1,
            )

            save_path = os.path.join(
                image_out_dir,
                spec["folder"],
                "prediction.png",
            )
            save_prediction(pred_rgb, save_path)
            saved_paths.append(save_path)
            print("[SAVED]   {}".format(save_path))

        except Exception as e:
            warnings.warn("[{}] inference failed: {}".format(spec["label"], e))

    print("============================================================")
    print("[DONE] Image output dir: {}".format(image_out_dir))
    print("[DONE] Saved predictions: {} / {}".format(len(saved_paths), len(PRED_SPECS)))
    for p in saved_paths:
        print("       - {}".format(p))

    return image_out_dir


# ======================================================================
# 7. RANDOM IMAGE SAMPLING
# ======================================================================
def list_test_images(dataset):
    img_dir = GT_IMG_DIR[dataset]

    valid_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

    image_names = [
        f for f in os.listdir(img_dir)
        if f.lower().endswith(valid_exts)
    ]

    image_names = sorted(image_names)

    if len(image_names) == 0:
        raise RuntimeError("No images found in: {}".format(img_dir))

    return image_names


def sample_images(dataset, num_images, seed=42):
    image_names = list_test_images(dataset)

    random.seed(seed)

    if num_images >= len(image_names):
        warnings.warn(
            "Requested {} images, but dataset only has {} images. "
            "Using all images.".format(num_images, len(image_names))
        )
        return image_names

    return random.sample(image_names, num_images)


# ======================================================================
# 8. MAIN
# ======================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Export WSSS-Tissue stage-2 predictions into 5 folders. "
                    "Supports one image or random N images."
    )

    parser.add_argument("--dataset", required=True, choices=["luad", "bcss"])

    parser.add_argument("--image-name", default=None,
                        help="Filename in Raw 40x test/img folder. "
                             "If provided, only this image is inferred.")

    parser.add_argument("--num-random", type=int, default=None,
                        help="Randomly sample N images from Raw 40x test/img.")

    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling images.")

    parser.add_argument("--base-dir", default=None,
                        help="WSSS-Tissue project root. "
                             "Default: directory containing this script.")

    parser.add_argument("--output-dir", default="visualize_out_v2")

    parser.add_argument("--n-class", type=int, default=4)

    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])

    parser.add_argument("--is-gm", action="store_true",
                        help="Enable Gate Mechanism, requires stage-1 checkpoint.")

    args = parser.parse_args()

    if args.image_name is not None and args.num_random is not None:
        raise ValueError("Please provide only one of --image-name or --num-random, not both.")

    if args.image_name is None and args.num_random is None:
        raise ValueError("Please provide either --image-name or --num-random.")

    if args.num_random is not None and args.num_random <= 0:
        raise ValueError("--num-random must be a positive integer.")

    base_dir = args.base_dir or os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, base_dir)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print("[INFO] Device  = {}".format(device))
    print("[INFO] Dataset = {} ({})".format(
        args.dataset,
        DATASET_FULL_NAME[args.dataset],
    ))
    print("[INFO] Output  = {}".format(args.output_dir))
    print("[INFO] BaseDir = {}".format(base_dir))
    print("[INFO] N-class = {}".format(args.n_class))

    if args.image_name is not None:
        image_names = [args.image_name]
        print("[INFO] Mode   = single image")
        print("[INFO] Image  = {}".format(args.image_name))

    else:
        image_names = sample_images(
            dataset=args.dataset,
            num_images=args.num_random,
            seed=args.seed,
        )
        print("[INFO] Mode   = random sample")
        print("[INFO] Random = {} images".format(len(image_names)))
        print("[INFO] Seed   = {}".format(args.seed))

    output_dirs = []

    for idx, image_name in enumerate(image_names, start=1):
        print("\n############################################################")
        print("[IMAGE {}/{}] {}".format(idx, len(image_names), image_name))
        print("############################################################")

        image_out_dir = visualize_one(
            image_name=image_name,
            dataset=args.dataset,
            base_dir=base_dir,
            output_dir=args.output_dir,
            device=device,
            n_class=args.n_class,
            is_gm=args.is_gm,
        )
        output_dirs.append(image_out_dir)

    print("\n============================================================")
    print("[ALL DONE]")
    print("[TOTAL IMAGES] {}".format(len(output_dirs)))
    print("[OUTPUT ROOT]  {}".format(args.output_dir))
    print("============================================================")


if __name__ == "__main__":
    main()