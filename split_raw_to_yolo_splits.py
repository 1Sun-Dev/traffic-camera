import random
from pathlib import Path
import shutil

# Thư mục ảnh & nhãn thô (đã trích từ video & gán nhãn bằng LabelImg)
RAW_IMG_DIR = Path("dataset/images_raw")
RAW_LABEL_DIR = Path("dataset/labels_raw")

# Thư mục gốc để tạo cấu trúc YOLO
OUT_ROOT = Path("dataset")

# Tỉ lệ chia
SPLITS = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1,
}

def main():
    # Tạo thư mục đích nếu chưa có
    for split in SPLITS.keys():
        (OUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Lấy danh sách ảnh (jpg, png)
    image_paths = list(RAW_IMG_DIR.glob("*.jpg")) + list(RAW_IMG_DIR.glob("*.png"))
    image_paths = sorted(image_paths)
    print(f"Found {len(image_paths)} images in images_raw")

    # Ghép ảnh với nhãn, chỉ giữ cặp có đủ cả 2
    pairs = []
    for img_path in image_paths:
        label_path = RAW_LABEL_DIR / (img_path.stem + ".txt")
        if label_path.exists():
            pairs.append((img_path, label_path))
        else:
            print(f"[WARN] No label for {img_path.name}, skip")

    print(f"Using {len(pairs)} image-label pairs")

    if not pairs:
        print("No image-label pairs found. Check labels_raw!")
        return

    random.seed(42)
    random.shuffle(pairs)

    n = len(pairs)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])
    n_test = n - n_train - n_val

    split_bounds = {
        "train": (0, n_train),
        "val": (n_train, n_train + n_val),
        "test": (n_train + n_val, n),
    }

    counts = {"train": 0, "val": 0, "test": 0}

    for split, (start, end) in split_bounds.items():
        for img_path, label_path in pairs[start:end]:
            dst_img = OUT_ROOT / "images" / split / img_path.name
            dst_lbl = OUT_ROOT / "labels" / split / label_path.name

            shutil.copy2(img_path, dst_img)
            shutil.copy2(label_path, dst_lbl)
            counts[split] += 1

    print("Done splitting:")
    for k, v in counts.items():
        print(f"  {k}: {v} images")

if __name__ == "__main__":
    main()
