import numpy as np
import cv2
import torch
from pathlib import Path
from typing import Union

def save_tensor_heatmap(tensor: torch.Tensor, save_path: Union[str, Path], colormap=cv2.COLORMAP_JET):
    """
    將 PyTorch 張量 (Tensor) 轉換為 OpenCV 熱力圖 (Colormap) 並儲存圖片。
    通常用於可視化遮罩 (Mask) 或權重矩陣。

    Args:
        tensor (torch.Tensor): 範圍通常介於 [0, 1] 的特徵圖或遮罩，例如 M_dark 或 M_halo。
        save_path (str or Path): 圖片儲存路徑。
        colormap (int): OpenCV 定義的色彩映射表，預設為 cv2.COLORMAP_JET。
    """
    # 安全性檢查：如果有梯度或在 GPU 上，需分離並搬回 CPU
    if isinstance(tensor, torch.Tensor):
        tensor_np = tensor.detach().squeeze().cpu().numpy()
    else:
        tensor_np = np.squeeze(tensor)

    # 將 [0, 1] 的浮點數轉換為 [0, 255] 的無號整數
    tensor_uint8 = (tensor_np * 255.0).clip(0, 255).astype(np.uint8)

    # 套用熱力圖 (Heatmap)
    heatmap = cv2.applyColorMap(tensor_uint8, colormap)

    # 儲存至指定路徑
    cv2.imwrite(str(save_path), heatmap)
