import os
import json
import shutil
from tqdm import tqdm
from pathlib import Path

SCENE_MAP = {"city street": "City_Street", "highway": "Highway", "residential": "Residential"}
MAX_PER_SCENE = 1000


def build_image_index(root_dir):
    print(f"Building image index for {root_dir}... (Recursive scan)")
    index = {}
    for root, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                if f not in index:
                    index[f] = os.path.join(root, f)
    print(f"Index built: {len(index)} images found.")
    return index


def get_dest_path(out_root, bucket, scene, folder, filename):
    target_dir = Path(out_root) / bucket / scene / folder
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / filename


def process_json(json_path, img_index, seg_root, out_root,
                 scene_counts_A):
    print(f"\nProcessing JSON: {json_path} ...")
    with open(json_path, 'r') as f:
        data = json.load(f)

    for item in tqdm(data):
        name = item['name']
        attr = item.get('attributes', {})
        time     = attr.get('timeofday', 'unknown').lower()
        scene_raw = attr.get('scene',    'unknown').lower()

        if scene_raw not in SCENE_MAP:
            continue
        scene_folder = SCENE_MAP[scene_raw]

        if name not in img_index:
            continue
        img_src = Path(img_index[name])

        # ── Bucket A：有語意 mask + daytime ─────────────────────────────
        # 用 seg mask 存在作為主要條件，充分利用全部 7000 張
        if time == 'daytime' and scene_counts_A[scene_folder] < MAX_PER_SCENE:
            seg_name = name.replace(".jpg", "_train_id.png")
            seg_src = None
            for split in ("train", "val"):
                candidate = Path(seg_root) / split / seg_name
                if candidate.exists():
                    seg_src = candidate
                    break

            if seg_src:
                shutil.copy2(img_src,
                             get_dest_path(out_root, "Bucket_A", scene_folder, "images", name))
                shutil.copy2(seg_src,
                             get_dest_path(out_root, "Bucket_A", scene_folder, "seg_masks", seg_name))
                scene_counts_A[scene_folder] += 1


def run_pipeline():
    import argparse
    parser = argparse.ArgumentParser(description="Collect BDD100K daytime images and semantic masks by scene.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True, help="Directory with train/ and val/ train-ID masks")
    parser.add_argument("--metadata", type=Path, nargs="+", required=True, help="BDD100K image attribute JSON files")
    args = parser.parse_args()
    img_index = build_image_index(args.images)
    scene_counts_A = {s: 0 for s in SCENE_MAP.values()}
    for path in args.metadata:
        process_json(path, img_index, args.masks, "data/ABC_Split", scene_counts_A)
    print(scene_counts_A)
    if not any(scene_counts_A.values()):
        parser.error("No matching daytime images and semantic masks.")


if __name__ == "__main__":
    run_pipeline()
