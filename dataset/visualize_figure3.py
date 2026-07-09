import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

# ─────────────────────────────────────────────────────────────
# 1. CONFIGURATION & PATHS
# ─────────────────────────────────────────────────────────────
OVERLAY_ALPHA = 0.4

GAP_INCHES = 0.08
CELL_INCHES = 1.3
LABEL_INCHES = 0.45
TITLE_PAD_INCHES = 0.3
LEGEND_INCHES = 0.45
MARGIN_L = 0.02
MARGIN_R = 0.02

N_IMG_COLS = 6
N_ROWS = 3

SAVE_ROOT = "./comparison_results"
PREDICT_ROOT = "./visualize_out_v2"

os.makedirs(SAVE_ROOT, exist_ok=True)

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "DejaVu Sans"


# ─────────────────────────────────────────────────────────────
# 2. DATA PATHS
# ─────────────────────────────────────────────────────────────
GT_IMG_PATHS = {
    "BCSS-WSSS": "./Raw/40x/BCSS-WSSS/test/img",
    "LUAD-HistoSeg": "./Raw/40x/LUAD-HistoSeg/test/img",
}

GT_MASK_PATHS = {
    "BCSS-WSSS": "./Raw/40x/BCSS-WSSS/test/mask",
    "LUAD-HistoSeg": "./Raw/40x/LUAD-HistoSeg/test/mask",
}

METHOD_PATHS = {
    "Bilinear": {
        "20x": {
            "BCSS-WSSS": "./Resolution/Bilinear/20x/BCSS-WSSS/test/img",
            "LUAD-HistoSeg": "./Resolution/Bilinear/20x/LUAD-HistoSeg/test/img",
        },
        "10x": {
            "BCSS-WSSS": "./Resolution/Bilinear/10x/BCSS-WSSS/test/img",
            "LUAD-HistoSeg": "./Resolution/Bilinear/10x/LUAD-HistoSeg/test/img",
        },
    },
    "STAR-RL": {
        "20x": {
            "BCSS-WSSS": "./Resolution/Start_rl/20x/BCSS-WSSS/test/img",
            "LUAD-HistoSeg": "./Resolution/Start_rl/20x/LUAD-HistoSeg/test/img",
        },
        "10x": {
            "BCSS-WSSS": "./Resolution/Start_rl/10x/BCSS-WSSS/test/img",
            "LUAD-HistoSeg": "./Resolution/Start_rl/10x/LUAD-HistoSeg/test/img",
        },
    },
}


# ─────────────────────────────────────────────────────────────
# 3. PALETTE / CLASS NAMES
# ─────────────────────────────────────────────────────────────
PALETTE = {
    "BCSS-WSSS": {
        0: (255, 0, 0),
        1: (0, 255, 0),
        2: (0, 0, 255),
        3: (153, 0, 255),
        4: (255, 255, 255),
    },
    "LUAD-HistoSeg": {
        0: (205, 51, 51),
        1: (0, 255, 0),
        2: (65, 105, 225),
        3: (255, 165, 0),
        4: (255, 255, 255),
    },
}

CLASS_NAMES = {
    "BCSS-WSSS": {
        0: "Tumor",
        1: "Stroma",
        2: "Lymphocyte",
        3: "Necrosis",
        4: "Background",
    },
    "LUAD-HistoSeg": {
        0: "TE",
        1: "NEC",
        2: "LYM",
        3: "TAS",
        4: "Background",
    },
}


# ─────────────────────────────────────────────────────────────
# 4. COLUMN SPECS
# ─────────────────────────────────────────────────────────────
PRED_SUBFOLDER_MAP = {
    ("Bilinear", "20x"): "20x_bilinear",
    ("Bilinear", "10x"): "10x_bilinear",
    ("STAR-RL", "20x"): "20x_start_rl",
    ("STAR-RL", "10x"): "10x_start_rl",
}

COL_SPECS = [
    {
        "label": "",
        "method": None,
        "scale": None,
        "image_key": None,
    },
    {
        "label": "40x",
        "method": None,
        "scale": None,
        "image_key": "40x",
    },
    {
        "label": "Bilinear\n20x→40x",
        "method": "Bilinear",
        "scale": "20x",
        "image_key": "Bilinear_20x",
    },
    {
        "label": "Bilinear\n10x→40x",
        "method": "Bilinear",
        "scale": "10x",
        "image_key": "Bilinear_10x",
    },
    {
        "label": "STAR-RL\n20x→40x",
        "method": "STAR-RL",
        "scale": "20x",
        "image_key": "STAR-RL_20x",
    },
    {
        "label": "STAR-RL\n10x→40x",
        "method": "STAR-RL",
        "scale": "10x",
        "image_key": "STAR-RL_10x",
    },
]


# ─────────────────────────────────────────────────────────────
# 5. HELPERS
# ─────────────────────────────────────────────────────────────
def check_exists(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} not found: {path}")


def load_rgb(path):
    check_exists(path, "Image")
    return np.array(Image.open(path).convert("RGB"))


def rgb_to_index_mask(pred_path, palette):
    check_exists(pred_path, "Prediction mask")

    pred_arr = np.array(Image.open(pred_path).convert("RGB"))
    h, w, _ = pred_arr.shape

    # default background = 4
    mask_indices = np.full((h, w), 4, dtype=np.uint8)

    for cls_id, color in palette.items():
        if cls_id == 4:
            continue

        match = np.all(
            np.abs(pred_arr.astype(np.int16) - np.array(color, dtype=np.int16)) < 25,
            axis=-1,
        )

        mask_indices[match] = cls_id

    return mask_indices


def load_palette_mask(mask_path):
    check_exists(mask_path, "Ground Truth mask")

    mask_pil = Image.open(mask_path)

    indices = np.array(mask_pil.convert("P"))
    rgb = np.array(mask_pil.convert("RGB"))

    return indices, rgb


def blend(img_rgb, mask_indices, palette, alpha):
    overlay = img_rgb.astype(np.float32).copy()

    for cls_id, color in palette.items():
        if cls_id == 4:
            continue

        overlay[mask_indices == cls_id] = (
            overlay[mask_indices == cls_id] * (1 - alpha)
            + np.array(color) * alpha
        )

    return np.clip(overlay, 0, 255).astype(np.uint8)


def make_image_files(filename):
    """
    Vì tất cả ảnh, mask và prediction đều cùng tên file,
    bạn chỉ cần truyền filename một lần.

    Ví dụ:
        filename = "387709-17172-46984.png"

    Khi đó:
        40x image        = filename
        Bilinear 20x     = filename
        Bilinear 10x     = filename
        STAR-RL 20x      = filename
        STAR-RL 10x      = filename
        GT mask          = filename
        prediction folder = filename bỏ đuôi .png
    """

    stem = os.path.splitext(filename)[0]

    return {
        "40x": filename,
        "Bilinear_20x": filename,
        "Bilinear_10x": filename,
        "STAR-RL_20x": filename,
        "STAR-RL_10x": filename,
        "gt_mask": filename,
        "prediction_folder": stem,
    }


def get_image_path(dataset, image_key, image_files):
    filename = image_files[image_key]

    if image_key == "40x":
        return os.path.join(
            GT_IMG_PATHS[dataset],
            filename,
        )

    if image_key == "Bilinear_20x":
        return os.path.join(
            METHOD_PATHS["Bilinear"]["20x"][dataset],
            filename,
        )

    if image_key == "Bilinear_10x":
        return os.path.join(
            METHOD_PATHS["Bilinear"]["10x"][dataset],
            filename,
        )

    if image_key == "STAR-RL_20x":
        return os.path.join(
            METHOD_PATHS["STAR-RL"]["20x"][dataset],
            filename,
        )

    if image_key == "STAR-RL_10x":
        return os.path.join(
            METHOD_PATHS["STAR-RL"]["10x"][dataset],
            filename,
        )

    raise ValueError(f"Unknown image_key: {image_key}")


def get_gt_mask_path(dataset, image_files):
    return os.path.join(
        GT_MASK_PATHS[dataset],
        image_files["gt_mask"],
    )


def get_prediction_path(image_files, spec):
    """
    Prediction path:
        PREDICT_ROOT / prediction_folder / sub_dir / prediction.png

    Ví dụ:
        visualize_out_v2/387709-17172-46984/Raw/prediction.png
    """

    sub_dir = PRED_SUBFOLDER_MAP.get(
        (spec["method"], spec["scale"]),
        "Raw",
    )

    return os.path.join(
        PREDICT_ROOT,
        image_files["prediction_folder"],
        sub_dir,
        "prediction.png",
    )


# ─────────────────────────────────────────────────────────────
# 6. BUILD FIGURE
# ─────────────────────────────────────────────────────────────
def build_dataset_figure(dataset, image_files, dpi=300):
    palette = PALETTE[dataset]
    cls_names = CLASS_NAMES[dataset]

    # Load GT mask
    gt_mask_path = get_gt_mask_path(dataset, image_files)
    gt_idx, gt_rgb = load_palette_mask(gt_mask_path)

    # Load 40x image
    base_40x_path = get_image_path(dataset, "40x", image_files)
    base_40x = load_rgb(base_40x_path)

    # Layout
    cell = CELL_INCHES
    gap = GAP_INCHES
    label = LABEL_INCHES
    ml = MARGIN_L
    mr = MARGIN_R
    title = TITLE_PAD_INCHES
    leg = LEGEND_INCHES

    fig_w = (
        ml
        + label
        + N_IMG_COLS * cell
        + (N_IMG_COLS - 1) * gap
        + mr
    )

    fig_h = (
        title
        + N_ROWS * cell
        + (N_ROWS - 1) * gap
        + leg
    )

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor("white")

    def to_fx(x_inch):
        return x_inch / fig_w

    def to_fy(y_inch):
        return y_inch / fig_h

    row_labels = ["Image", "Predict", "Ground Truth"]

    for r in range(N_ROWS):

        row_bottom_inch = (
            leg
            + (N_ROWS - 1 - r) * (cell + gap)
        )

        # Row label
        ax_lbl = fig.add_axes([
            to_fx(ml),
            to_fy(row_bottom_inch),
            to_fx(label - gap),
            to_fy(cell),
        ])

        ax_lbl.text(
            0.5,
            0.5,
            row_labels[r],
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
            rotation=90,
            transform=ax_lbl.transAxes,
        )

        ax_lbl.axis("off")

        # Image columns
        for c, spec in enumerate(COL_SPECS):

            col_left_inch = (
                ml
                + label
                + c * (cell + gap)
            )

            ax = fig.add_axes([
                to_fx(col_left_inch),
                to_fy(row_bottom_inch),
                to_fx(cell),
                to_fy(cell),
            ])

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
                spine.set_edgecolor("#cccccc")

            # Column titles
            if r == 0:
                ax.set_title(
                    spec["label"],
                    fontsize=8,
                    fontweight="bold",
                    pad=4,
                    linespacing=1.3,
                )

            # Column 0 = GT mask preview
            if c == 0:
                if r == 2:
                    ax.imshow(gt_rgb, aspect="auto")
                else:
                    ax.axis("off")
                continue

            # Load image for this column
            img_key = spec["image_key"]

            if img_key == "40x":
                img_now = base_40x
            else:
                img_path = get_image_path(dataset, img_key, image_files)
                img_now = load_rgb(img_path)

            # Row 0: image
            if r == 0:
                ax.imshow(img_now, aspect="auto")

            # Row 1: prediction overlay
            elif r == 1:
                pred_file = get_prediction_path(image_files, spec)

                if os.path.exists(pred_file):
                    p_idx = rgb_to_index_mask(
                        pred_file,
                        palette,
                    )

                    ax.imshow(
                        blend(
                            img_now,
                            p_idx,
                            palette,
                            OVERLAY_ALPHA,
                        ),
                        aspect="auto",
                    )
                else:
                    print(f"[WARNING] Missing prediction: {pred_file}")
                    ax.imshow(img_now, aspect="auto")

            # Row 2: ground truth overlay
            elif r == 2:
                ax.imshow(
                    blend(
                        img_now,
                        gt_idx,
                        palette,
                        OVERLAY_ALPHA,
                    ),
                    aspect="auto",
                )

    # Legend
    patches = [
        mpatches.Patch(
            facecolor=np.array(palette[cid]) / 255.0,
            edgecolor="#333333",
            linewidth=0.8,
            label=cls_names[cid],
        )
        for cid in palette
    ]

    img_area_center = to_fx(
        ml
        + label
        + N_IMG_COLS * cell / 2
        + (N_IMG_COLS - 1) * gap / 2
    )

    fig.legend(
        handles=patches,
        loc="lower center",
        ncol=len(palette),
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(
            img_area_center,
            to_fy(leg * 0.3),
        ),
        bbox_transform=fig.transFigure,
    )

    return fig


# ─────────────────────────────────────────────────────────────
# 7. EXECUTION
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # =========================================================
    # CHỈ CẦN SỬA TÊN FILE Ở 2 DÒNG NÀY
    # =========================================================
    BCSS_IMAGE = "TCGA-E2-A14N-DX1_xmin21383_ymin66838_MPP-0.2500+134.png"
    LUAD_IMAGE = "409891-35010-31396.png"
    # =========================================================

    tasks = [
        {
            "dataset": "BCSS-WSSS",
            "save_name": "Comparison_BCSS_specific",
            "image_files": make_image_files(BCSS_IMAGE),
        },
        {
            "dataset": "LUAD-HistoSeg",
            "save_name": "Comparison_LUAD_specific",
            "image_files": make_image_files(LUAD_IMAGE),
        },
    ]

    for task in tasks:

        dataset_name = task["dataset"]
        image_files = task["image_files"]
        save_name = task["save_name"]

        print("============================================================")
        print(f"Processing {dataset_name}")
        print("------------------------------------------------------------")
        print(f"Filename         : {image_files['40x']}")
        print(f"GT mask          : {image_files['gt_mask']}")
        print(f"Prediction folder: {image_files['prediction_folder']}")
        print("============================================================")

        fig = build_dataset_figure(
            dataset=dataset_name,
            image_files=image_files,
            dpi=300,
        )

        png_path = os.path.join(
            SAVE_ROOT,
            f"{save_name}.png",
        )

        fig.savefig(
            png_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )

        pdf_path = os.path.join(
            SAVE_ROOT,
            f"{save_name}.pdf",
        )

        fig.savefig(
            pdf_path,
            bbox_inches="tight",
            pad_inches=0.02,
        )

        plt.close(fig)

        print(f"Saved PNG → {png_path}")
        print(f"Saved PDF → {pdf_path}")