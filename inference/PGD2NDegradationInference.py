#!/usr/bin/env python3
"""
PG-D2N 實體退化推論模型 (Physical Degradation Inference)

實作 PG-D2N 階段一的離線合成 (Day-to-Fake-Night) 推論，
將日間影像轉為具有精確物理大氣光學退化的夜間底圖。
"""

import torch
from torchvision.utils import save_image
from pathlib import Path
from kornia.color import rgb_to_hsv, hsv_to_rgb
from inference.BaseInferenceModel import BaseInferenceModel
from pg_d2n.dark_model import PhysicalDegradationPipeline
from pg_d2n.dataset import SCENE_CONFIGS, SCENE_MODE_DICT
from utils.visualization import save_tensor_heatmap

class PGD2NDegradationInference(BaseInferenceModel):
    """
    PG-D2N 退化推論模型

    將白天圖片 (I_day) 透過訓練好的極輕量 CNN 退化網路，
    生成降光權重 (M_dark) 並經過物理 Gamma 映射，輸出擬真的黑夜底圖 (I_dark)。

    Args:
        scene_mode (int): 場景代碼 (1=ALL, 2=City Street, 3=Highway, 4=Residential)
                          對應 SCENE_CONFIGS[scene]["dark"] 的推論期空間特化渲染參數
    """

    def __init__(self, model_path, device='cuda', scene_mode=1, save_mask=True, save_heatmap=False):
        super().__init__(model_path, device, n_iter=1, save_mask=save_mask, save_heatmap=save_heatmap)
        scene_str = SCENE_MODE_DICT.get(scene_mode, "ALL")
        if scene_str not in SCENE_CONFIGS:
            print(f"Warning: Unknown scene_mode '{scene_mode}', falling back to 'ALL'")
            scene_str = "ALL"
        self.scene_mode = scene_mode
        self.render_cfg = SCENE_CONFIGS[scene_str]["dark"]
        # 保留屬性供 __repr__ / load_model 使用
        self.kappa    = self.render_cfg["kappa"]
        self.g_max    = self.render_cfg["g_max"]
        self.e_target = self.render_cfg["e_target"]

    def load_model(self):
        """加載 PG-D2N 退化管線模型"""
        self.model = PhysicalDegradationPipeline().to(self.device)

        self.model.load_state_dict(
            torch.load(self.model_path, map_location=self.device, weights_only=True)
        )
        self.model.eval()

        print(f"[OK] PG-D2N darkening model loaded: {self.model_path.name}")
        print(f"   Device: {self.device}")
        print(f"   Params: [kappa={self.kappa}, g_max={self.g_max}, e_target={self.e_target}]")

    def get_k_env(self, g, device):
        """環境線性衰減係數，g ∈ [1, 4]，從 SCENE_CONFIGS dark.k_env_ranges 讀取。"""
        ranges = self.render_cfg["k_env_ranges"]
        idx = 0 if g <= 1 else 1 if g <= 2 else 2 if g <= 3 else 3
        lo, hi = ranges[idx]
        k = torch.empty(1, device=device).uniform_(lo, hi)
        return torch.clamp(k.squeeze(), 0.02, 0.95)

    def inference(self, input_tensor, g=1.0):
        """
        執行退化推理 (Day-to-Night)

        Args:
            input_tensor (torch.Tensor): 輸入白天光照圖像 (B, 3, H, W)
            g (float): 環境物理增益參數

        Returns:
            dict: {
                'enhanced': 退化後的夜間圖像張量,
                'M_dark': 退化權重矩陣
            }
        """
        self.model.eval()
        device = input_tensor.device

        with torch.no_grad():
            # 1. 預測黑暗潛力圖 M_dark
            M_dark = self.model(input_tensor)

            # 2. 計算曝光補償系數 g_exp
            I_day_gray = torch.mean(input_tensor, dim=1, keepdim=True)
            E = torch.mean(I_day_gray, dim=(2, 3), keepdim=True)
            g_exp = torch.clamp(E / self.e_target, 1.0, self.g_max)

            # 3. 計算全域線性衰減 (Linear Attenuation)
            k_env = self.get_k_env(g, device)
            # 整合曝光補償至線性部分，確保底光抽離強度符合場景亮度
            k_total = torch.clamp(k_env / g_exp, 0.0, 1.0)

            # 4. 計算聯動 Gamma 映射 (Linear-Catalyzed Non-linear)
            # 核心邏輯：「底光流失得越嚴重（1-k_total 越大），非線性的暗化吞噬才應該跟著越深。」
            cfg = self.render_cfg
            suppression_intensity = 1.0 - k_total
            g_clamped = min(g, cfg["g_clamp_max"])
            g_phy = 1.0 + (g_clamped - 1.0) * cfg["g_phy_scale"]
            gamma = 1.0 + cfg["kappa"] * (g_phy / cfg["gamma_divisor"]) * suppression_intensity * M_dark
            gamma = torch.clamp(gamma, 1.0, cfg["gamma_ceil"])

            # 5. HSV 渲染 (不使用硬門檻，避免色塊)
            hsv = rgb_to_hsv(input_tensor)
            h = hsv[:, 0:1, :, :]
            s = hsv[:, 1:2, :, :]
            v = hsv[:, 2:3, :, :]

            # 步驟一：執行全域物理退化 (k_total 線性衰減)
            v_global = k_total * v
            v_global = torch.clamp(v_global, 0.0, 1.0)
            hsv_global = torch.cat([h, s, v_global], dim=1)
            I_global = hsv_to_rgb(hsv_global)

            # 步驟二：執行空間非均勻對應 (Gamma 映射)
            # 💡 新增：飽和度動態調整 (Saturation Adjustment)
            # M_dark 高 (暗區) -> 去飽和 (失色變灰)
            # M_dark 低 (光源) -> 提升飽和 (顏色鮮豔)
            g_ratio = min((g_clamped - 1.0) / 3.0, 1.0)
            s_suppress = M_dark * g_ratio * cfg["s_suppress_scale"]
            s_boost    = (1.0 - M_dark) * g_ratio * cfg["s_boost_scale"]
            s_dark     = torch.clamp(s * (1.0 - s_suppress + s_boost), 0.0, 1.0)

            # I_dark = k_total * (I_day ^ gamma)
            v_dark = k_total * torch.pow(v + 1e-6, gamma)
            v_dark = torch.clamp(v_dark, 0.0, 1.0)

            hsv_dark = torch.cat([h, s_dark, v_dark], dim=1)
            I_dark = hsv_to_rgb(hsv_dark)

            # 最終 clamp 確保在有效範圍內
            I_dark = torch.clamp(I_dark, 0.0, 1.0)

        return {
            'enhanced': I_dark,   # 兼容 BaseInferenceModel 內的儲存邏輯代碼
            'global': I_global,   # 僅包含全域線性衰減的圖
            'M_dark': M_dark      # 權重遮罩，可用於視覺化檢驗
        }

    def save_results(self, results, output_dir, image_name):
        """
        保存 PG-D2N Fake-Night 推理結果
        """

        # 保存 Fake-Night 模擬圖像
        save_image(
            results['enhanced'],
            output_dir / f'{image_name}.png'
        )

        if self.save_mask:
            # 保存全域衰減圖 (k_env 作用後)
            save_image(
                results['global'],
                output_dir / f'{image_name}_global.png'
            )

        if self.save_mask:
            # 保存 M_dark 遮罩圖進行視覺化檢視
            save_image(
                results['M_dark'],
                output_dir / f'{image_name}_M_dark.png'
            )

        if self.save_heatmap:
            # 2. 熱力圖遮罩
            save_tensor_heatmap(
                results['M_dark'],
                output_dir / f'{image_name}_M_dark_heatmap.png'
            )

    def run(self, image_path, output_dir, g=1.0):
        """
        覆寫 Base 流程以支持 g 參數與檔名後綴
        """
        if self.model is None:
            self.load_model()

        image_path = Path(image_path)
        # 檔名加入 g 參數
        g_suffix = f"_g{g:g}"
        image_name = f"{image_path.stem}{g_suffix}"

        input_tensor = self.preprocess(image_path)
        results = self.inference(input_tensor, g=g)
        results['input'] = input_tensor

        self.save_results(results, Path(output_dir), image_name)
        return results

    def __repr__(self):
        return (f"PGD2NDegradationInference("
                f"model='{self.model_path.name}', "
                f"device='{self.device}', "
                f"kappa={self.kappa}, g_max={self.g_max}, e_target={self.e_target})")
