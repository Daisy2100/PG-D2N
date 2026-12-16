from pathlib import Path
from PIL import Image
import torch
import numpy as np
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from pg_d2n.config import SCENE_MODE_DICT, SCENE_CONFIGS

# 定義 Cityscapes TrainId (0~18) 與論文中 PG-D2N 的物理遮罩映射關係
# 詳見論文與對照表 3.2.2 節 (發光體與衰減材質)
CITYSCAPES_MAPPING = {
    # === 降光模型 (Degradation) 需要的聚合物理遮罩 ===
    'deg_sky':    [10],                          # sky (死黑，θ=1.0)
    'deg_flat':   [0, 1, 2, 3, 4],               # road, sidewalk, building, wall, fence (中等漫射 θ~U(0.55,0.70))
    'deg_nature': [8, 9],                          # vegetation, terrain (重度降光 θ~U(0.75,0.90))
    'deg_light':  [6],                             # traffic light ONLY (自發光體，θ=0.0)
    'deg_distractor_candidate': [7, 13, 14, 15, 16, 17, 18],  # traffic sign + vehicles (被動高光 θ~U(0.10,0.25))

    # === 光暈模型 (Halo) 需要的細緻材質分類 (Table 3.4 PBR 漫反射率) ===
    'halo_sky':           [10],
    'halo_flat':          [0, 1, 2, 3, 4],
    'halo_building':      [2, 3, 4],
    'halo_nature':        [8, 9],
    'halo_human':         [11, 12],          # ✅ 移除 pole (5)，pole 歸入 sign 組
    'halo_vehicle':       [13, 14, 15, 16, 17, 18],  # ✅ 移除 7，traffic sign 不是車輛
    'halo_traffic_light': [6],
    'halo_sign':          [5, 7],            # ✅ 兩者都是高逆向反光材質，應壓制
}

class CityscapesDegradationDataset(Dataset):
    """
    PG-D2N 專用資料集載入器 (DataLoader)
    Read daytime RGB images and BDD100K semantic train IDs.
    Each group in CITYSCAPES_MAPPING yields a binary mask.

    新增參數 `use_semantic_mask` 以允許在消融實驗中關閉語意遮罩。
    當關閉時，回傳的 `gis_masks` 將會是與輸入尺寸相符的零張量，
    以保證上層訓練程式碼在沒有語意資訊時仍能正常執行。
    """
    def __init__(self, img_dirs, label_dirs, target_size=(512, 1024), use_semantic_mask: bool = True):
        if isinstance(img_dirs, (str, Path)):
            img_dirs = [img_dirs]
        if isinstance(label_dirs, (str, Path)):
            label_dirs = [label_dirs]

        self.img_files = []
        self.label_files = []
        self.target_size = target_size

        for img_dir, label_dir in zip(img_dirs, label_dirs):
            img_p = Path(img_dir)
            label_p = Path(label_dir)

            # 讀取檔名，假設 img 和 label 檔名相對應，或者以相同前綴命名
            curr_img_files = sorted(list(img_p.glob("*.png")) + list(img_p.glob("*.jpg")))
            curr_label_files = sorted(list(label_p.glob("*.png")))

            if not curr_img_files or len(curr_img_files) != len(curr_label_files):
                raise ValueError(f"Expected one mask per image in {img_p} and {label_p}")
            for image, mask in zip(curr_img_files, curr_label_files):
                if mask.stem not in (image.stem, image.stem + "_train_id"):
                    raise ValueError(f"Image/mask mismatch: {image.name}, {mask.name}")
            self.img_files.extend(curr_img_files)
            self.label_files.extend(curr_label_files)

        print(f"Dataset initialized: Loaded {len(self.img_files)} pairs")

        # Flag: 是否使用語意遮罩（預設 True）
        self.use_semantic_mask = bool(use_semantic_mask)

    def __len__(self):
        return min(len(self.img_files), len(self.label_files))

    def _create_binary_mask(self, label_array, class_ids):
        """根據給定的類別 ID 列表，將 Mask 轉為 0/1 的二值化張量"""
        # 確保 label_array 是 2D (H, W)，如果讀作 3D (H, W, 3) 則只取第一個通道
        if len(label_array.shape) == 3:
            label_array = label_array[:, :, 0]

        mask = np.isin(label_array, class_ids)
        return torch.from_numpy(mask).float().unsqueeze(0)  # [1, H, W]

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        label_path = self.label_files[idx]

        # 讀取影像與標籤
        img = Image.open(img_path).convert('RGB')
        label = Image.open(label_path) # 標籤通常是單通道 (L 或 P mode)

        # 進行 Resize 以防 GPU 顯存不足 (Cityscapes 原始 1024x2048 太大)
        img = TF.resize(img, self.target_size, interpolation=Image.BILINEAR)
        label = TF.resize(label, self.target_size, interpolation=Image.NEAREST)

        # 影像轉 Tensor [0, 1]
        img_tensor = TF.to_tensor(img)

        # 標籤轉 Numpy array 來加速 Mapping
        label_array = np.array(label)

        # 產出物理遮罩
        gis_masks = {}
        H, W = self.target_size[0], self.target_size[1]

        if not self.use_semantic_mask:
            # 消融實驗：關閉語意遮罩，回傳與影像同尺寸的零遮罩
            for key in CITYSCAPES_MAPPING.keys():
                gis_masks[key] = torch.zeros(1, H, W)
        else:
            for key, class_ids in CITYSCAPES_MAPPING.items():
                gis_masks[key] = self._create_binary_mask(label_array, class_ids)

        return img_tensor, gis_masks, str(img_path.name)
