import os
import cv2
from tqdm import tqdm

# ============ 配置區域 ============
SOURCE_BUCKET_A = r"data/ABC_Split/Bucket_A"
TARGET_DIR = r"data/Bucket_A_Processed"
TARGET_SIZE = (256, 144)
SCENES = ["City_Street", "Highway", "Residential"]
# =================================

IMG_EXTS = {'.jpg', '.jpeg', '.png'}

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def process_scene(scene_name):
    print(f"\nProcessing scene: {scene_name}")

    src_img_dir = os.path.join(SOURCE_BUCKET_A, scene_name, "images")
    src_mask_dir = os.path.join(SOURCE_BUCKET_A, scene_name, "seg_masks")

    dst_img_dir = os.path.join(TARGET_DIR, scene_name, "images")
    dst_label_dir = os.path.join(TARGET_DIR, scene_name, "labels")

    ensure_dir(dst_img_dir)
    ensure_dir(dst_label_dir)

    if not os.path.exists(src_img_dir):
        print(f"Error: Could not find image path {src_img_dir}")
        return

    img_files = [f for f in os.listdir(src_img_dir) if os.path.splitext(f)[1].lower() in IMG_EXTS]
    print(f"Found {len(img_files)} images")

    total_processed = 0
    missing_masks = 0

    for img_name in tqdm(img_files, desc=f"Processing {scene_name}"):
        img_path = os.path.join(src_img_dir, img_name)
        base_name = os.path.splitext(img_name)[0]

        # BDD100k Segmentation Label naming rules
        mask_name = base_name + "_train_id.png"
        mask_path = os.path.join(src_mask_dir, mask_name)

        if not os.path.exists(mask_path):
            alt_mask_path = os.path.join(src_mask_dir, base_name + ".png")
            if os.path.exists(alt_mask_path):
                mask_path = alt_mask_path
                mask_name = base_name + ".png"
            else:
                missing_masks += 1
                continue

        try:
            # 1. Process image
            img = cv2.imread(img_path)
            if img is None:
                continue
            img_resized = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(os.path.join(dst_img_dir, img_name), img_resized)

            # 2. Process mask
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            mask_resized = cv2.resize(mask, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(dst_label_dir, mask_name), mask_resized)

            total_processed += 1
        except Exception as e:
            print(f"Error {img_name}: {e}")

    print(f"Finished {scene_name}: Success {total_processed}, Missing {missing_masks}")

def main():
    print("============================================================")
    print(" Bucket A - Dataset Preprocessing (Resize for Training)")
    print(f" Source: {SOURCE_BUCKET_A}")
    print(f" Target: {TARGET_DIR}")
    print(f" Size:   {TARGET_SIZE}")
    print("============================================================")

    for scene in SCENES:
        process_scene(scene)

    print("\nAll Bucket A scenes processed successfully!")

if __name__ == "__main__":
    main()
