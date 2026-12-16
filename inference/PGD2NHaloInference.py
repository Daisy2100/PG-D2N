"""
PG-D2N 光暈合成推論模型 V4 (Flare7K-based Halo Synthesis)

核心改動（相對於所有舊版本）：
  - CNN (HaloCNN V2) 只輸出 Ms（光源遮罩）
  - 渲染完全交給 Flare7K 模板：
      Scattering Flare → Glow（散射光暈）
      Reflective Flare → Ghost（反射鬼影，光學對稱位置）
  - 模板縮放依 Ms 能量值自適應
  - Screen Blend 合成（對應 Flare7K 論文）

使用前提：
  Flare7K template directory:
    flare7k_root/
    ├── Scattering_Flare/
    │   └── Compound_Flare/
    └── Reflective_Flare/     ← 鬼影用
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from pathlib import Path
import random
import math
from inference.BaseInferenceModel import BaseInferenceModel
from pg_d2n.halo_model import HaloCNN
from utils.visualization import save_tensor_heatmap

EPSILON = 1e-6


# ── Flare7K 模板載入器 ────────────────────────────────────────────────────────

class Flare7KLoader:
    """
    從 Flare7K 資料集載入散射光暈與反射鬼影模板。

    模板是 RGBA 或 RGB 透明背景圖，可直接 Screen Blend 到底圖上。
    """

    def __init__(self, flare7k_root: str, device: str = 'cuda'):
        self.root   = Path(flare7k_root)
        self.device = device

        self.scatter_paths   = self._scan(self.root / 'Scattering_Flare' / 'Compound_Flare')
        self.reflect_paths   = self._scan(self.root / 'Reflective_Flare')

        print(f"Flare7K loaded: {len(self.scatter_paths)} scattering, "
              f"{len(self.reflect_paths)} reflective")

    @staticmethod
    def _scan(folder: Path) -> list[Path]:
        if not folder.exists():
            return []
        exts = {'.png', '.jpg', '.jpeg'}
        return [p for p in folder.rglob('*') if p.suffix.lower() in exts]

    def _load_tensor(self, path: Path, target_size: tuple[int, int]) -> torch.Tensor:
        """載入模板為 (1, 3, H, W) tensor，值域 [0, 1]"""
        img = Image.open(path).convert('RGB')
        img = img.resize((target_size[1], target_size[0]), Image.BILINEAR)
        t   = transforms.ToTensor()(img).unsqueeze(0).to(self.device)
        return t

    def random_scatter(self, size: tuple[int, int]) -> torch.Tensor:
        """隨機取一張散射光暈模板"""
        if not self.scatter_paths:
            return torch.zeros(1, 3, *size, device=self.device)
        return self._load_tensor(random.choice(self.scatter_paths), size)

    def random_reflective(self, size: tuple[int, int]) -> torch.Tensor:
        """隨機取一張反射鬼影模板"""
        if not self.reflect_paths:
            return torch.zeros(1, 3, *size, device=self.device)
        return self._load_tensor(random.choice(self.reflect_paths), size)


# ── 渲染工具函數 ───────────────────────────────────────────────────────────────

def _gaussian_1d(sigma: float, ks: int, device) -> torch.Tensor:
    x = torch.arange(ks, device=device) - ks // 2
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _separable_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 2D Gaussian blur，速度快"""
    if sigma < 0.5:
        return x
    ks  = max(3, int(math.ceil(sigma * 6)) | 1)
    dev = x.device
    k   = _gaussian_1d(sigma, ks, dev)

    kh  = k.view(1, 1, 1, ks).expand(x.shape[1], 1, 1, ks)
    kv  = k.view(1, 1, ks, 1).expand(x.shape[1], 1, ks, 1)

    out = F.conv2d(x, kh, padding=(0, ks // 2), groups=x.shape[1])
    out = F.conv2d(out, kv, padding=(ks // 2, 0), groups=x.shape[1])
    return out


def screen_blend(base: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
    """
    Screen Blend（濾色混合模式）
    公式：result = 1 - (1 - base) * (1 - layer)
    確保過曝區域不會異常擴張（Flare7K 論文明確使用此模式）
    """
    return (1.0 - (1.0 - base) * (1.0 - layer)).clamp(0.0, 1.0)


def _find_source_centroids(Ms_2d: torch.Tensor,
                            threshold: float = 0.2,
                            min_area: int = 4,
                            max_sources: int = 12) -> list[tuple[int, int, float]]:
    """
    連通域分析：找 Ms 中所有獨立光源的質心與能量。

    使用 scipy（CPU），因為推論階段不需要微分。

    Args:
        Ms_2d      (H, W) tensor : 光源遮罩
        threshold  float         : 二值化門檻
        min_area   int           : 最小連通域面積（過濾雜點）
        max_sources int          : 最多處理幾個光源（防止效能問題）

    Returns:
        List of (cy, cx, energy) — 質心座標與平均能量
    """
    try:
        from scipy import ndimage
        import numpy as np
    except ImportError:
        # scipy 不可用時退化為單質心
        Ms_cpu = Ms_2d.cpu().numpy()
        total  = Ms_cpu.sum() + 1e-6
        gy, gx = np.mgrid[0:Ms_2d.shape[0], 0:Ms_2d.shape[1]]
        cy = float((Ms_cpu * gy).sum() / total)
        cx = float((Ms_cpu * gx).sum() / total)
        return [(int(cy), int(cx), float(Ms_2d.max().item()))]

    import numpy as np

    Ms_np   = Ms_2d.cpu().float().numpy()
    binary  = (Ms_np > threshold).astype(np.uint8)
    labeled, n_comp = ndimage.label(binary)

    sources = []
    for label_id in range(1, n_comp + 1):
        region = (labeled == label_id)
        area   = region.sum()
        if area < min_area:
            continue

        # ✅ 新增：長寬比過濾，排除細長邊緣線（真光源是圓形/方形）
        rows = np.any(region, axis=1)
        cols = np.any(region, axis=0)
        row_min, row_max = np.where(rows)[0][[0, -1]]
        col_min, col_max = np.where(cols)[0][[0, -1]]
        h = row_max - row_min + 1
        w = col_max - col_min + 1
        aspect = max(h, w) / (min(h, w) + 1e-6)
        if aspect > 4.0:      # 長寬比 > 4:1 → 邊緣線，跳過
            continue

        # 加權質心（以 Ms 能量為權重）
        energy_map = Ms_np * region
        total      = energy_map.sum() + 1e-6
        gy, gx     = np.mgrid[0:Ms_np.shape[0], 0:Ms_np.shape[1]]
        cy = float((energy_map * gy).sum() / total)
        cx = float((energy_map * gx).sum() / total)
        energy = float(energy_map.max())

        sources.append((int(cy), int(cx), energy, int(area), region))

    # 依能量降序排列，最多取 max_sources 個
    sources.sort(key=lambda s: s[2], reverse=True)
    return sources[:max_sources]


def _place_template_at(flare_template: torch.Tensor,
                        cy: int, cx: int,
                        H: int, W: int,
                        intensity: float,
                        color: torch.Tensor) -> torch.Tensor:
    """
    將 Flare7K 模板平移到 (cy, cx) 並染色。

    Args:
        flare_template (1, 3, H, W)
        cy, cx         int          : 目標質心座標
        H, W           int          : 圖像尺寸
        intensity      float        : 強度縮放
        color          (1, 3, 1, 1) : 光源色彩

    Returns:
        (1, 3, H, W) 對齊染色後的光暈層
    """
    ty, tx = H // 2, W // 2
    dy = cy - ty
    dx = cx - tx

    theta = torch.tensor([
        [1.0, 0.0, -2.0 * dx / W],
        [0.0, 1.0, -2.0 * dy / H],
    ], dtype=torch.float32, device=flare_template.device).unsqueeze(0)

    grid      = F.affine_grid(theta, flare_template.shape, align_corners=False)
    flare_pos = F.grid_sample(flare_template, grid,
                               mode='bilinear', padding_mode='zeros',
                               align_corners=False)

    # ✅ 去飽和：模板本身有固有顏色（青/黃），先取亮度再染色，否則混色異常
    lum = flare_pos.max(dim=1, keepdim=True)[0]   # (1, 1, H, W)
    lum = lum.expand_as(flare_pos)                 # (1, 3, H, W)

    return (lum * intensity * color).clamp(0.0, 1.0)


def _shape_glow(region_np, H: int, W: int,
                intensity: float, color: torch.Tensor,
                sigma: float, device) -> torch.Tensor:
    """
    形狀適應性光暈：以 Ms 遮罩輪廓為底，Gaussian 模糊擴散
    不再用圓形 Gaussian，改用真實光源輪廓 → 貼合燈殼形狀
    """
    import numpy as np
    region_t = torch.from_numpy(region_np.astype(np.float32)).to(device)
    region_t = region_t.unsqueeze(0).unsqueeze(0)           # (1, 1, H, W)
    blurred  = _separable_blur(region_t, sigma)              # 沿形狀擴散
    blurred  = blurred.expand(1, 3, H, W)                   # (1, 3, H, W)
    return (blurred * intensity * color).clamp(0.0, 1.0)


def _get_source_color(cy: int, cx: int, I_day: torch.Tensor,
                      device, area: int = 100) -> torch.Tensor:
    """
    取光源遮罩中心 20% 面積範圍的平均顏色
    比取最亮像素更穩定，避免反光高光造成顏色偏白
    """
    H, W = I_day.shape[2], I_day.shape[3]

    # 20% 面積對應的採樣半徑：π*r² = 0.2 * area
    # r 為採樣半徑，最小為 2 像素 (4x4 區域)
    r = max(2, int(math.sqrt(area * 0.2 / math.pi)))

    y0 = max(0, int(cy) - r)
    y1 = min(H, int(cy) + r + 1)
    x0 = max(0, int(cx) - r)
    x1 = min(W, int(cx) + r + 1)

    patch = I_day[0, :, y0:y1, x0:x1]          # (3, h, w)

    # 執行空間平均
    if patch.numel() > 0:
        color_mean = patch.mean(dim=[1, 2])    # (3,)
    else:
        color_mean = torch.tensor([1.0, 1.0, 1.0], device=device)

    # ✅ 飽和度提升：從灰點往外拉伸，讓光源顏色更鮮豔
    # 公式：boosted = gray + factor * (color - gray)
    gray = color_mean.mean()
    sat_factor = 1.3                        # 稍微提升鮮豔度即可，避免過飽和
    color_sat = gray + sat_factor * (color_mean - gray)
    color_sat = torch.clamp(color_sat, 0.0, 1.0)

    color = color_sat.view(1, 3, 1, 1)

    # 拉高亮度讓 flare 夠亮，但限制不過曝 (稍微下修避免光暈過白)
    return torch.clamp(color * 1.8, 0.0, 1.0)


def align_flare_multi_source(flare_loader,
                              Ms: torch.Tensor,
                              I_day: torch.Tensor,
                              g: float,
                              H: int, W: int,
                              scene_config: dict = None) -> torch.Tensor:
    """
    多光源版本：為每個獨立光源各放一張 Flare7K 模板。

    流程：
      1. 連通域分析找出所有獨立光源（位置 + 能量）
      2. 每個光源取一張隨機模板，縮放到對應位置
      3. 計算該光源的局部色彩（避免全圖平均）
      4. Screen Blend 累積所有光源的光暈

    Args:
        flare_loader             : Flare7KLoader 實例
        Ms      (1, 1, H, W)    : 光源遮罩
        I_day   (1, 3, H, W)    : 白天圖
        g       float           : 環境增益
        H, W    int             : 圖像尺寸
        scene_config dict       : 場景光暈參數

    Returns:
        glow_total (1, 3, H, W) : 所有光源累積的光暈層
    """
    Ms_2d    = Ms[0, 0]   # (H, W)
    device   = Ms.device

    if scene_config is None:
        scene_config = {}

    energy_scale_coef = scene_config.get("energy_scale_coef", 0.02)
    energy_threshold = scene_config.get("energy_threshold", 0.45)
    flare_count_max = scene_config.get("flare_count_max", 3)
    burst_threshold = scene_config.get("burst_threshold", 0.70)
    glow_radius_scale = scene_config.get("glow_radius_scale", 50)
    flare_intensity_scale = scene_config.get("flare_intensity_scale", 0.3)

    # ✅ 限制物理強度最大，防止 g=4 時星芒與光暈過度爆炸
    # g=4 的物理強度對齊原本 g=3
    g_clamped = min(g, 3.0)
    energy_scale = energy_scale_coef * (g_clamped ** 2.0)

    # ── 1. 找所有獨立光源 ────────────────────────────────────────────────
    # 尋找門檻可以比渲染門檻稍低，確保不會漏抓
    sources = _find_source_centroids(Ms_2d, threshold=max(0.2, energy_threshold - 0.1), min_area=16)

    if not sources:
        return torch.zeros(1, 3, H, W, device=device)

    # ── 2. 每個光源各放一張模板，累積 Screen Blend ────────────────────────
    glow_total  = torch.zeros(1, 3, H, W, device=device)
    flare_count = 0          # 星芒模板計數

    for cy, cx, energy, area, region in sources:
        # ✅ 修正：能量不足不渲染（過濾天空噪點/邊緣殘影）
        if energy < energy_threshold:
            continue

        # ── 加入隨機強度擾動（±25%，避免所有光源等強）
        rand_scale = random.uniform(0.75, 1.0)
        intensity  = min(energy * energy_scale * rand_scale, 0.35)  # cap at 0.35 (nighttime realistic)

        # ✅ 修正：改用面積自適應平均採樣，比取最亮像素更穩定
        color = _get_source_color(cy, cx, I_day, device, area=area)

        # ── 分級渲染 ─────────────────────────────────────────────────
        # ✅ 修正：點光源才套星芒，面光源一律用 Gaussian 漫射 (避免大面積尾燈出現爆炸星芒)
        is_point_source = (area < 150)

        if energy > burst_threshold and flare_count < flare_count_max and is_point_source:
            # 強點光源 → Flare7K 星芒模板
            tmpl  = flare_loader.random_scatter((H, W))
            # ✅ 星芒強度單獨縮放，避免蓋過整個畫面
            layer = _place_template_at(tmpl, cy, cx, H, W,
                                        intensity * flare_intensity_scale, color)
            flare_count += 1
        else:
            # 中弱光源 或 大面積面光源 → 形狀適應性光暈
            # ✅ 從原本的圓形 Gaussian 改為依形狀模糊，模糊半徑不超過 20px
            radius = int(energy * glow_radius_scale)
            sigma  = min(float(radius) * 0.6, 20.0)
            layer  = _shape_glow(region, H, W,
                                 intensity * 0.55, color, sigma, device)

        # Screen Blend 累積（防止多光源疊加過曝）
        glow_total = screen_blend(glow_total, layer)

    return glow_total


def place_ghost_symmetric(reflective_template: torch.Tensor,
                           Ms: torch.Tensor,
                           I_dark: torch.Tensor,
                           g: float) -> torch.Tensor:
    """
    依光學對稱性先驗放置反射鬼影（對應 SGLFR-Net 公式 5）。

    光學對稱性：鬼影位置 = 光源位置繞光學中心 180° 旋轉。
    強度：g < 1.5 時不顯示，g=4 時最強。

    Args:
        reflective_template (1, 3, H, W): Flare7K 鬼影模板
        Ms                  (1, 1, H, W): 光源遮罩
        I_dark              (1, 3, H, W): 暗化底圖
        g                   float        : 環境增益

    Returns:
        ghost_layer (1, 3, H, W): 鬼影層
    """
    # 強度隨 g 增加（g < 1.5 不出現）
    # ✅ 限制物理強度最大，防止 g=4 時鬼影過強
    # g=4 的物理強度對齊原本 g=3
    g_clamped = min(g, 3.0)
    intensity = max(0.0, (g_clamped - 1.5) * 0.06)
    if intensity < 0.01:
        return torch.zeros_like(I_dark)

    # 光學對稱翻轉（繞圖像中心 180°）
    Ms_flipped  = torch.flip(Ms,  dims=[-1, -2])
    tmpl_flipped = torch.flip(reflective_template, dims=[-1, -2])

    # 在對稱位置放置鬼影（稍作模糊使其自然）
    ghost = _separable_blur(tmpl_flipped, sigma=5.0) * intensity
    return ghost.clamp(0.0, 1.0)


# ── 主推論類別 ────────────────────────────────────────────────────────────────

class PGD2NHaloInference(BaseInferenceModel):
    """
    PG-D2N 光暈合成推論 V4 (Flare7K-based)

    流程：
      1. HaloCNN V2 預測 Ms（光源遮罩）
      2. Flare7K 散射模板對齊到 Ms → Glow 層
      3. Flare7K 反射模板放到光學對稱位置 → Ghost 層
      4. Screen Blend 合成到 I_dark

    Args:
        model_path    (str | Path): HaloCNN V2 權重路徑
        flare7k_root  (str | Path): Flare7K 資料集根目錄
        device        (str)       : 'cuda' or 'cpu'
    """

    def __init__(self,
                 model_path,
                 flare7k_root = Path(__file__).resolve().parents[1] / "assets" / "Flare7K",
                 device: str = 'cuda',
                 target_size=None,
                 save_mask: bool = True,
                 save_heatmap: bool = True):
        super().__init__(model_path, device, n_iter=1,
                         save_mask=save_mask, save_heatmap=save_heatmap)
        self.target_size  = target_size
        self.flare7k_root = flare7k_root
        self.flare_loader = None

    def load_model(self):
        self.model = HaloCNN().to(self.device)

        state = torch.load(self.model_path, map_location=self.device, weights_only=True)
        # 相容舊版 checkpoint key
        if any(k.startswith('halo_cnn.') for k in state.keys()):
            state = {k.replace('halo_cnn.', ''): v
                     for k, v in state.items() if k.startswith('halo_cnn.')}
        self.model.load_state_dict(state)
        self.model.eval()

        # 初始化 Flare7K 載入器
        self.flare_loader = Flare7KLoader(self.flare7k_root, self.device)
        print(f"PG-D2N Halo V4 (Flare7K) loaded: {self.model_path.name}")
        print(f"   Device: {self.device}")

    # ------------------------------------------------------------------
    # 預處理
    # ------------------------------------------------------------------
    def preprocess(self, day_image_path, dark_image_path=None, m_dark_path=None):
        to_tensor     = transforms.ToTensor()
        day_image_path = Path(day_image_path)
        img_day       = Image.open(day_image_path).convert('RGB')

        if self.target_size is not None:
            W, H = self.target_size[1], self.target_size[0]
            img_day = img_day.resize((W, H), Image.BILINEAR)

        I_day  = to_tensor(img_day).unsqueeze(0).to(self.device)
        result = {'I_day': I_day, 'I_dark': None}

        if dark_image_path is not None:
            img_dark = Image.open(Path(dark_image_path)).convert('RGB')
            if self.target_size is not None:
                img_dark = img_dark.resize((W, H), Image.BILINEAR)
            result['I_dark'] = to_tensor(img_dark).unsqueeze(0).to(self.device)

        return result

    # ------------------------------------------------------------------
    # 推論主體
    # ------------------------------------------------------------------
    def inference(self, input_dict: dict) -> dict:
        if self.model is None:
            self.load_model()
        self.model.eval()

        I_day  = input_dict['I_day']
        I_dark = input_dict.get('I_dark')
        if I_dark is None:
            I_dark = I_day
        g      = input_dict.get('g', 1.0)
        scene_config = input_dict.get('scene_config', None)

        B, C, H, W = I_day.shape

        with torch.no_grad():

            # ── Step 1: CNN 預測光源遮罩 Ms ─────────────────────────────
            Ms = self.model(I_day)   # (B, 1, H, W)

            # ✅ Step 1.5: 用模糊後的 Ms 對 I_dark 做 V channel 補償
            # 關鍵：先對 Ms 做 Gaussian 模糊，讓提亮邊界自然過渡，避免「硬邊光環」
            from kornia.color import rgb_to_hsv, hsv_to_rgb

            Ms_soft = _separable_blur(Ms, sigma=12.0)   # sigma 控制過渡寬度
            Ms_soft = Ms_soft / (Ms_soft.max() + 1e-6)  # 正規化

            # g=4 的物理強度對齊原本 g=3
            g_clamped = min(g, 3.0)
            g_ratio = min((g_clamped - 1.0) / 3.0, 1.0)
            hsv_dark = rgb_to_hsv(I_dark)
            v_dark   = hsv_dark[:, 2:3]
            hsv_day  = rgb_to_hsv(I_day)
            v_day    = hsv_day[:, 2:3]

            comp_ratio = scene_config.get("light_compensation_ratio", 0.6) if scene_config else 0.6

            # 線性補償：Ms_soft 越高，補回越多原始亮度
            v_comp = v_dark + Ms_soft * g_ratio * (v_day - v_dark) * comp_ratio
            v_comp = torch.clamp(v_comp, 0.0, 1.0)

            hsv_dark[:, 2:3] = v_comp
            I_dark = hsv_to_rgb(hsv_dark)

            # ── Step 2: 多光源對齊 → 每個光源各放一張 Flare7K 模板 ────
            glow_layer = align_flare_multi_source(
                self.flare_loader, Ms, I_day, g, H, W, scene_config=scene_config
            )

            # ── Step 3: 從 Flare7K 取反射鬼影模板 → 光學對稱位置 ────────
            reflect_tmpl = self.flare_loader.random_reflective((H, W))
            ghost_layer  = place_ghost_symmetric(
                reflect_tmpl, Ms, I_dark, g=g
            )

            # ── Step 4: Screen Blend 合成（Flare7K 論文標準做法）────────
            I_with_glow  = screen_blend(I_dark,       glow_layer)
            I_result     = screen_blend(I_with_glow,  ghost_layer)

            # 視覺化用：合成遮罩
            M_halo = torch.max(
                glow_layer.mean(dim=1, keepdim=True),
                ghost_layer.mean(dim=1, keepdim=True)
            )

        return {
            'enhanced'  : I_result,
            'M_bulb'    : Ms,          # 統一命名為 M_bulb
            'M_halo'    : M_halo,
            'glow_layer': glow_layer,
            'ghost_layer': ghost_layer,
        }

    # ------------------------------------------------------------------
    # 儲存與執行介面
    # ------------------------------------------------------------------
    def save_results(self, results: dict, output_dir: Path, image_name: str):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. 最終合成結果 (彩色)
        save_image(results['enhanced'], output_dir / f'{image_name}.png')

        # 2. 光源遮罩 (M_bulb)
        if self.save_mask:
            save_image(results['M_bulb'], output_dir / f'{image_name}_M_bulb.png')
            if self.save_heatmap:
                save_tensor_heatmap(results['M_bulb'], output_dir / f'{image_name}_M_bulb_heatmap.png')

        # 3. 最終光暈遮罩 (M_halo)
        if self.save_mask:
            save_image(results['M_halo'], output_dir / f'{image_name}_M_halo.png')
            if self.save_heatmap:
                save_tensor_heatmap(results['M_halo'], output_dir / f'{image_name}_M_halo_heatmap.png')

    def run(self, day_image_path, output_dir,
            dark_image_path=None, m_dark_path=None, g=1.0, scene_config=None):
        if self.model is None:
            self.load_model()

        image_name = f"{Path(day_image_path).stem}_g{g:g}"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        input_dict = self.preprocess(day_image_path, dark_image_path, m_dark_path)
        input_dict['g'] = g
        if scene_config is not None:
            input_dict['scene_config'] = scene_config
        results = self.inference(input_dict)
        self.save_results(results, output_dir, image_name)
        print(f"Halo V4 done: {image_name} → {output_dir}")
        return results

    def __repr__(self):
        return (f"PGD2NHaloInference_V4(Flare7K, "
                f"model='{self.model_path.name}', "
                f"device='{self.device}')")
