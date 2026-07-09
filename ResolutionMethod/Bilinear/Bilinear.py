import shutil
from pathlib import Path
from PIL import Image

# ----------------------------------
# INPUT
# ----------------------------------

SRC_20X = Path(
"/mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/dataset/Raw/20x/LUAD-HistoSeg"
)

SRC_10X = Path(
"/mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/dataset/Raw/10x/LUAD-HistoSeg"
)

# ----------------------------------
# OUTPUT
# ----------------------------------

OUT_20X = Path(
"/mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/dataset/Resolution/Bilinear/20x/LUAD-HistoSeg"
)

OUT_10X = Path(
"/mmlab_students/storageStudents/nguyenvd/uit_medseg/Conference/dataset/Resolution/Bilinear/10x/LUAD-HistoSeg"
)


IMG_EXT={".png",".jpg",".jpeg",".tif",".tiff"}

TARGET_SIZE=(224,224)


def is_image(f):
    return f.suffix.lower() in IMG_EXT


# ----------------------------------
# create folder structure
# ----------------------------------

def make_dirs(root):

    (root/"train").mkdir(parents=True,exist_ok=True)

    for split in ["valid","test"]:
        (root/split/"img").mkdir(parents=True,exist_ok=True)
        (root/split/"mask").mkdir(parents=True,exist_ok=True)


# ----------------------------------
# bilinear upsampling
# ----------------------------------

def upsample_dataset(src_root, out_root):

    print(f"Processing {src_root}")

    # ---------- train ----------
    for f in (src_root/"train").iterdir():

        if f.is_file() and is_image(f):

            save_path=out_root/"train"/f.name

            with Image.open(f) as img:

                up=img.resize(
                    TARGET_SIZE,
                    Image.Resampling.BILINEAR
                )

                up.save(save_path)


    # ---------- valid/test ----------
    for split in ["valid","test"]:

        img_dir=src_root/split/"img"

        for f in img_dir.iterdir():

            if f.is_file() and is_image(f):

                save_path=out_root/split/"img"/f.name

                with Image.open(f) as img:

                    up=img.resize(
                        TARGET_SIZE,
                        Image.Resampling.BILINEAR
                    )

                    up.save(save_path)


        # copy masks unchanged
        src_mask=src_root/split/"mask"
        dst_mask=out_root/split/"mask"

        for m in src_mask.iterdir():
            if m.is_file():
                shutil.copy2(
                    m,
                    dst_mask/m.name
                )


# ----------------------------------
# MAIN
# ----------------------------------

if __name__=="__main__":

    make_dirs(OUT_20X)
    make_dirs(OUT_10X)

    # 112 -> 224
    upsample_dataset(
        SRC_20X,
        OUT_20X
    )

    # 56 -> 224
    upsample_dataset(
        SRC_10X,
        OUT_10X
    )

    print("\nDone.")