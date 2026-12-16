"""Light-source prediction and its training loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.losses import area_normalized_loss

EPSILON = 1e-6


# ── HaloCNN（架構不變）─────────────────────────────────────────────────────────

class HaloCNN(nn.Module):
    def __init__(self, num_kernels: int = 32):
        super().__init__()

        self.enc1 = nn.Sequential(
            nn.Conv2d(3, num_kernels, 3, 1, padding=1),
            nn.InstanceNorm2d(num_kernels),
            nn.ReLU(inplace=True),
        )
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(num_kernels, num_kernels * 2, 3, 1, padding=1),
            nn.InstanceNorm2d(num_kernels * 2),
            nn.ReLU(inplace=True),
        )
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(num_kernels * 2, num_kernels * 2, 3, 1, padding=2, dilation=2),
            nn.InstanceNorm2d(num_kernels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_kernels * 2, num_kernels * 2, 3, 1, padding=4, dilation=4),
            nn.InstanceNorm2d(num_kernels * 2),
            nn.ReLU(inplace=True),
        )

        self.up2  = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec2 = nn.Sequential(
            nn.Conv2d(num_kernels * 4, num_kernels, 3, 1, padding=1),
            nn.InstanceNorm2d(num_kernels),
            nn.ReLU(inplace=True),
        )

        self.up1  = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec1 = nn.Sequential(
            nn.Conv2d(num_kernels * 2, num_kernels, 3, 1, padding=1),
            nn.InstanceNorm2d(num_kernels),
            nn.ReLU(inplace=True),
        )

        self.out_conv = nn.Conv2d(num_kernels, 1, 3, 1, padding=1)
        self.sigmoid  = nn.Sigmoid()

    def forward(self, I_day: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(I_day)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        b  = self.bottleneck(p2)
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.sigmoid(self.out_conv(d1))


# ── 輔助損失函數 ──────────────────────────────────────────────────────────

def _blob_compactness(Ms: torch.Tensor) -> torch.Tensor:
    """
    實心斑塊約束：
    - 7x7 侵蝕：排除 1~2px 細線
    - kernel=21 方向懲罰：抑制水平/垂直條狀激活（鍍鉻邊緣）
    """
    Ms_eroded = -F.max_pool2d(-Ms, kernel_size=7, stride=1, padding=3)
    thin_activation = F.relu(Ms - Ms_eroded * 1.2)

    Ms_h = F.avg_pool2d(Ms, kernel_size=(1, 21), stride=1, padding=(0, 10))
    Ms_v = F.avg_pool2d(Ms, kernel_size=(21, 1), stride=1, padding=(10, 0))
    line_penalty = torch.mean(F.relu(Ms_h - 0.25) + F.relu(Ms_v - 0.25))

    return torch.mean(thin_activation) + line_penalty * 0.8


# ── HaloSourceLoss V6（語意驅動簡化版）────────────────────────────────────────

class HaloSourceLoss(nn.Module):
    """
    簡化後的語意損失函數：
    1. Emitter (L_emit): 紅色與琥珀色候選光源的 Ms 應趨近 1.0。
    2. Suppression (L_suppress): 非發光類別（路面、建築、天空等）獨立正規化後趨近 0.0。
    3. Structural (L_compact + L_sparse): 確保 Ms 是實心且稀疏的。
    """
    def __init__(self,
                 w_emit=25.0,
                 w_suppress=20.0,
                 w_compact=50.0,
                 w_sparse=8.0,
                 scene_mode=1):
        super().__init__()
        from pg_d2n.dataset import SCENE_CONFIGS, SCENE_MODE_DICT
        scene_name = SCENE_MODE_DICT.get(scene_mode, "ALL")
        scene_config = SCENE_CONFIGS.get(scene_name, {}).get("halo", {})

        self.w_emit     = scene_config.get("w_emit", w_emit)
        self.w_suppress = scene_config.get("w_suppress", w_suppress)
        self.w_compact  = scene_config.get("w_compact", w_compact)
        self.w_sparse   = scene_config.get("w_sparse", w_sparse)

    def forward(self, Ms, I_day, gis_masks):
        device = Ms.device
        zeros  = torch.zeros_like(Ms)

        # ── Step 1: 提取圖像物理特徵（用於正向錨點） ────────────────────────
        I_r = I_day[:, 0:1, :, :]
        I_g = I_day[:, 1:2, :, :]
        I_b = I_day[:, 2:3, :, :]

        # 紅色煞車燈：I_r >> I_g, I_b
        M_red = (
            (I_r > 0.55).float() *
            (I_r > I_g * 2.5).float() *
            (I_r > I_b * 2.5).float()
        )
        # 琥珀色（方向燈）：紅橙色調
        M_amber = (
            (I_r > 0.50).float() *
            (I_g > 0.20).float() *
            (I_b < 0.15).float()
        )
        # 最終正向錨點（純圖像物理特徵）
        M_source = torch.clamp(M_red + M_amber, 0.0, 1.0).detach()

        # ── Step 2: 負向抑制（語意驅動，各自獨立） ──────────────────────────
        non_emitter_keys = [
            'halo_flat', 'halo_building', 'halo_nature',
            'halo_sky',  'halo_sign',     'halo_pole',
            'halo_human','halo_void',
        ]

        L_emit     = area_normalized_loss(M_source, Ms, 1.0)
        L_suppress = sum(
            area_normalized_loss(
                gis_masks.get(k, zeros).to(device), Ms, 0.0
            )
            for k in non_emitter_keys
        )
        L_compact = _blob_compactness(Ms)
        L_sparse  = torch.mean(Ms)

        L_total = (self.w_emit     * L_emit     +
                   self.w_suppress * L_suppress +
                   self.w_compact  * L_compact  +
                   self.w_sparse   * L_sparse)

        return L_total, {
            'L_total':    L_total.item(),
            'L_emit':     L_emit.item(),
            'L_suppress': L_suppress.item(),
            'L_compact':  L_compact.item(),
            'L_sparse':   L_sparse.item(),
            'Ms_mean':    Ms.mean().item(),
            'Ms_max':     Ms.max().item(),
        }
