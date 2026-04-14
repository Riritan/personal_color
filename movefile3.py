import os
import shutil
import random
import math

# 원본 데이터셋(클래스별 폴더가 들어있는 루트)
DATASET_DIR = "./all_dataset"

# 분리하여 저장할 루트
OUTPUT_DIR = "./split_all_dataset5"

# 재현 가능한 분할을 위해 시드 고정
SEED = 42
random.seed(SEED)

# 허용 확장자
EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')

# 비율
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.6, 0.2, 0.2

classes = [d for d in os.listdir(DATASET_DIR)
           if os.path.isdir(os.path.join(DATASET_DIR, d))]

for cls in classes:
    cls_path = os.path.join(DATASET_DIR, cls)
    images = [f for f in os.listdir(cls_path) if f.lower().endswith(EXTS)]
    images.sort()                 # 정렬 후
    random.shuffle(images)        # 섞어서 편향 방지

    n = len(images)
    n_train = math.floor(n * TRAIN_RATIO)
    n_val   = math.floor(n * VAL_RATIO)
    n_test  = n - n_train - n_val  # 나머지 전부 test

    train_images = images[:n_train]
    val_images   = images[n_train:n_train + n_val]
    test_images  = images[n_train + n_val:]

    # 폴더 생성
    train_dir = os.path.join(OUTPUT_DIR, "train", cls)
    val_dir   = os.path.join(OUTPUT_DIR, "val", cls)
    test_dir  = os.path.join(OUTPUT_DIR, "test", cls)
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # 파일 이동 (원본 보존하려면 shutil.copy2 로 변경)
    for img in train_images:
        shutil.copy2(os.path.join(cls_path, img), os.path.join(train_dir, img))
    for img in val_images:
        shutil.copy2(os.path.join(cls_path, img), os.path.join(val_dir, img))
    for img in test_images:
        shutil.copy2(os.path.join(cls_path, img), os.path.join(test_dir, img))

    print(f"[{cls}] train: {len(train_images)}, val: {len(val_images)}, test: {len(test_images)}")

print("✅ 60:20:20 분할 완료!")
