import shutil
from pathlib import Path
from PIL import Image
from collections import Counter

# ------------------------
# Paths
# ------------------------

SRC_ROOT = Path(
"./Raw/40x/LUAD-HistoSeg"
)

OUT_20X = Path(
"./Raw/20x/LUAD-HistoSeg"
)

OUT_10X = Path(
"./Raw/10x/LUAD-HistoSeg"
)

IMG_EXT = {".png",".jpg",".jpeg",".tif",".tiff"}


def is_image(f):
    return f.suffix.lower() in IMG_EXT


# ------------------------
# Collect image files only
# ------------------------

def get_image_files():

    files=[]

    # train
    for f in (SRC_ROOT/"train").iterdir():
        if f.is_file() and is_image(f):
            files.append(("train",f))

    # valid/test images only
    for split in ["valid","test"]:
        img_dir = SRC_ROOT/split/"img"

        for f in img_dir.iterdir():
            if f.is_file() and is_image(f):
                files.append((split,f))

    return files


# ------------------------
# Check 224x224
# ------------------------

def check_shapes():

    counter=Counter()
    wrong=[]

    for split,f in get_image_files():

        with Image.open(f) as img:
            size=img.size
            counter[size]+=1

            if size!=(224,224):
                wrong.append(str(f))

    print("\nShape statistics")
    for k,v in counter.items():
        print(k,v)

    if len(wrong)==0:
        print("\nAll images are 224x224")
    else:
        print("\nNon 224x224 files:")
        for x in wrong[:20]:
            print(x)


# ------------------------
# Create folders
# ------------------------

def make_dirs(root):

    (root/"train").mkdir(parents=True,exist_ok=True)

    for split in ["valid","test"]:
        (root/split/"img").mkdir(parents=True,exist_ok=True)
        (root/split/"mask").mkdir(parents=True,exist_ok=True)


# ------------------------
# Resize images only
# ------------------------

def resize_images(target_root,target_size):

    print(f"Resizing images -> {target_size}")

    for split,src in get_image_files():

        if split=="train":
            dst=target_root/"train"/src.name
        else:
            dst=target_root/split/"img"/src.name

        with Image.open(src) as img:

            resized=img.resize(
                target_size,
                Image.Resampling.LANCZOS
            )

            resized.save(dst)


# ------------------------
# Copy masks unchanged
# ------------------------

def copy_masks(target_root):

    for split in ["valid","test"]:

        src_mask_dir=SRC_ROOT/split/"mask"
        dst_mask_dir=target_root/split/"mask"

        for f in src_mask_dir.iterdir():

            if f.is_file():
                shutil.copy2(f,dst_mask_dir/f.name)

    print("Masks copied.")


# ------------------------
# Main
# ------------------------

if __name__=="__main__":

    check_shapes()

    # 20x
    make_dirs(OUT_20X)
    resize_images(OUT_20X,(112,112))
    copy_masks(OUT_20X)

    # 10x
    make_dirs(OUT_10X)
    resize_images(OUT_10X,(56,56))
    copy_masks(OUT_10X)

    print("\nDone.")