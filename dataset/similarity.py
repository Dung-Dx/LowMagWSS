import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from image_similarity_measures.quality_metrics import fsim


# ============================================================
# SAVE ROOT
# ============================================================

SAVE_ROOT = "./comparison_results"
os.makedirs(SAVE_ROOT, exist_ok=True)


# ============================================================
# PATH CONFIG
# ============================================================

GT_PATHS = {
    "BCSS-WSSS":
        "./Raw/40x/BCSS-WSSS/test/img",

    "LUAD-HistoSeg":
        "./Raw/40x/LUAD-HistoSeg/test/img",
}

METHOD_PATHS = {

    "Bilinear": {
        "10x": {
            "BCSS-WSSS":
                "./Resolution/Bilinear/10x/BCSS-WSSS/test/img",

            "LUAD-HistoSeg":
                "./Resolution/Bilinear/10x/LUAD-HistoSeg/test/img",
        },

        "20x": {
            "BCSS-WSSS":
                "./Resolution/Bilinear/20x/BCSS-WSSS/test/img",

            "LUAD-HistoSeg":
                "./Resolution/Bilinear/20x/LUAD-HistoSeg/test/img",
        }
    },

    "STAR-RL": {
        "10x": {
            "BCSS-WSSS":
                "./Resolution/Start_rl/10x/BCSS-WSSS/test/img",

            "LUAD-HistoSeg":
                "./Resolution/Start_rl/10x/LUAD-HistoSeg/test/img",
        },

        "20x": {
            "BCSS-WSSS":
                "./Resolution/Start_rl/20x/BCSS-WSSS/test/img",

            "LUAD-HistoSeg":
                "./Resolution/Start_rl/20x/LUAD-HistoSeg/test/img",
        }
    }
}


# ============================================================
# IMAGE UTIL
# ============================================================

VALID_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def get_image_list(folder):

    return sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(VALID_EXT)
    ])


def load_image(path):

    img = cv2.imread(path)

    if img is None:
        raise ValueError(f"Cannot read {path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return img


# ============================================================
# GMSD
# ============================================================

def gmsd(img1, img2):

    img1 = cv2.cvtColor(img1.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    img2 = cv2.cvtColor(img2.astype(np.uint8), cv2.COLOR_RGB2GRAY)

    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)

    gx1 = cv2.Sobel(img1, cv2.CV_32F, 1, 0, 3)
    gy1 = cv2.Sobel(img1, cv2.CV_32F, 0, 1, 3)

    gx2 = cv2.Sobel(img2, cv2.CV_32F, 1, 0, 3)
    gy2 = cv2.Sobel(img2, cv2.CV_32F, 0, 1, 3)

    g1 = np.sqrt(gx1 ** 2 + gy1 ** 2)
    g2 = np.sqrt(gx2 ** 2 + gy2 ** 2)

    T = 170

    gms = (2 * g1 * g2 + T) / (g1 ** 2 + g2 ** 2 + T)

    return np.std(gms)


# ============================================================
# METRICS
# ============================================================

def compute_metrics(gt, pred):

    gt = gt.astype(np.float32)
    pred = pred.astype(np.float32)

    psnr = compare_psnr(gt, pred, data_range=255)

    ssim = compare_ssim(
        gt,
        pred,
        channel_axis=2,
        data_range=255
    )

    fsim_value = fsim(gt, pred)

    gmsd_value = gmsd(gt, pred)

    return psnr, ssim, fsim_value, gmsd_value


# ============================================================
# EVALUATION
# ============================================================

results = []

for method in METHOD_PATHS:

    for scale in METHOD_PATHS[method]:

        for dataset in METHOD_PATHS[method][scale]:

            print("=" * 60)
            print(method, scale, dataset)

            gt_dir = GT_PATHS[dataset]
            pred_dir = METHOD_PATHS[method][scale][dataset]

            files = get_image_list(gt_dir)

            psnr_list = []
            ssim_list = []
            fsim_list = []
            gmsd_list = []

            for file_name in tqdm(files):

                gt_path = os.path.join(gt_dir, file_name)
                pred_path = os.path.join(pred_dir, file_name)

                if not os.path.exists(pred_path):
                    continue

                gt = load_image(gt_path)
                pred = load_image(pred_path)

                if gt.shape != pred.shape:
                    continue

                psnr, ssim, fsim_value, gmsd_value = compute_metrics(gt, pred)

                psnr_list.append(psnr)
                ssim_list.append(ssim)
                fsim_list.append(fsim_value)
                gmsd_list.append(gmsd_value)

            result = {
                "Dataset": dataset,
                "Method": method,
                "Scale": scale,
                "PSNR": np.mean(psnr_list),
                "SSIM": np.mean(ssim_list),
                "FSIM": np.mean(fsim_list),
                "GMSD": np.mean(gmsd_list),
            }

            results.append(result)

            print(result)


# ============================================================
# SAVE CSV
# ============================================================

df = pd.DataFrame(results)

csv_path = os.path.join(SAVE_ROOT, "summary_results.csv")

df.to_csv(csv_path, index=False)

print("\nSaved CSV:")
print(csv_path)


# ============================================================
# BAR PLOT
# ============================================================

metrics = ["PSNR", "SSIM", "FSIM", "GMSD"]

for dataset in df["Dataset"].unique():

    dataset_df = df[df["Dataset"] == dataset]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes = axes.flatten()

    for i, metric in enumerate(metrics):

        ax = axes[i]

        labels = [
            f"{m}\n{s}"
            for m, s in zip(
                dataset_df["Method"],
                dataset_df["Scale"]
            )
        ]

        values = dataset_df[metric]

        ax.bar(labels, values)

        ax.set_title(f"{dataset} - {metric}")
        ax.set_ylabel(metric)

    plt.tight_layout()

    save_path = os.path.join(
        SAVE_ROOT,
        f"{dataset}_metrics_barplot.png"
    )

    plt.savefig(save_path, dpi=300)

    plt.close()

    print("Saved:", save_path)