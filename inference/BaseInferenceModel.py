#!/usr/bin/env python3
"""
推理模型基類

定義所有推理模型的統一接口和通用邏輯
"""

import torch
from torchvision import transforms
from PIL import Image
from pathlib import Path
from abc import ABC, abstractmethod

class BaseInferenceModel(ABC):
    """
    推理模型抽象基類

    定義統一的推理流程和接口，子類需實現具體的推理邏輯

    Attributes:
        model_path (Path): 模型權重檔案路徑
        device (torch.device): 計算設備
        n_iter (int): 迭代次數
        model: 模型實例（由子類初始化）
    """

    def __init__(self, model_path, device='cuda', n_iter=3, save_mask=False, save_heatmap=False):
        """
        初始化推理模型

        Args:
            model_path (str/Path): 模型權重檔案路徑
            device (str): 計算設備 ('cuda' 或 'cpu')
            n_iter (int): 迭代次數
            save_mask (bool): 是否輸出遮罩 (預設為 True)
            save_heatmap (bool): 是否輸出熱力圖 (預設為 False)

        Raises:
            FileNotFoundError: 當模型檔案不存在時
        """
        self.model_path = Path(model_path)
        self.device = torch.device(
            device if torch.cuda.is_available() and device == 'cuda' else 'cpu'
        )
        self.n_iter = n_iter
        self.save_mask = save_mask
        self.save_heatmap = save_heatmap
        self.model = None

        # 驗證模型檔案存在
        if not self.model_path.exists():
            raise FileNotFoundError(f"模型檔案不存在: {self.model_path}")

    @abstractmethod
    def load_model(self):
        """
        加載模型（子類必須實現）

        子類應實現：
        1. 導入模型類
        2. 初始化模型實例
        3. 加載權重
        4. 設置為評估模式
        5. 賦值給 self.model
        """
        pass

    def preprocess(self, image_path):
        """
        圖像預處理

        Args:
            image_path (str/Path): 輸入圖像路徑

        Returns:
            torch.Tensor: 預處理後的張量 (B, C, H, W)

        Raises:
            FileNotFoundError: 當圖像檔案不存在時
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"圖像檔案不存在: {image_path}")

        img = Image.open(image_path).convert('RGB')
        transform = transforms.ToTensor()
        return transform(img).unsqueeze(0).to(self.device)

    @abstractmethod
    def inference(self, input_tensor):
        """
        執行推理（子類必須實現）

        Args:
            input_tensor (torch.Tensor): 輸入張量 (B, C, H, W)

        Returns:
            dict: 包含推理結果的字典，至少包含 'enhanced' 鍵

        Example:
            >>> return {
            >>>     'enhanced': enhanced_tensor,
            >>>     'gamma_maps': gamma_maps,
            >>>     # 其他輸出...
            >>> }
        """
        pass

    @abstractmethod
    def save_results(self, results, output_dir, image_name):
        """
        保存結果（子類必須實現）

        Args:
            results (dict): 推理結果字典（來自 inference 方法）
            output_dir (Path): 輸出目錄
            image_name (str): 圖像名稱（不含副檔名）

        子類應實現：
        1. 保存增強後的圖像
        2. 保存中間結果（如 Gamma Maps）
        3. 保存對比圖或其他可視化結果
        """
        pass
