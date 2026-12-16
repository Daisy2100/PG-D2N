import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.losses import area_normalized_loss, get_spatial_gradient

NUM_KERNELS = 32
EPSILON = 1e-6

class LightDegradationCNN(nn.Module):
    def __init__(self, num_kernels=NUM_KERNELS):
        super(LightDegradationCNN, self).__init__()

        # 第 1 層：局部細節 (視野 3x3)
        self.conv1 = nn.Conv2d(3, num_kernels, 3, 1, padding=1, bias=True)

        # 第 2 層：擴張視野 (dilation=2, 視野擴大到 7x7)
        self.conv2 = nn.Conv2d(num_kernels, num_kernels, 3, 1, padding=2, dilation=2, bias=True)

        # 第 3 層：再次擴張 (dilation=4, 視野擴大到 15x15)
        self.conv3 = nn.Conv2d(num_kernels, num_kernels, 3, 1, padding=4, dilation=4, bias=True)

        # 第 4 層：極大視野 (dilation=8, 視野擴大到 31x31)
        self.conv4 = nn.Conv2d(num_kernels, num_kernels, 3, 1, padding=8, dilation=8, bias=True)

        # 第 5 層：輸出 (還原邊緣)
        self.conv5 = nn.Conv2d(num_kernels, 1, 3, 1, padding=1, bias=True)

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, I_day):
        x = self.relu(self.conv1(I_day))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        return self.sigmoid(self.conv5(x))

# Paper name for the original darkening network.
DegradationCNN = LightDegradationCNN


class PhysicalDegradationPipeline(nn.Module):
    def __init__(self, kappa=2.5, g_max=2.0, e_target=0.4):
        super(PhysicalDegradationPipeline, self).__init__()
        self.estimator = LightDegradationCNN()
        self.kappa = kappa
        self.g_max = g_max
        self.e_target = e_target

    def forward(self, I_day):
        """
        僅估計黑暗潛力圖 M_dark
        渲染邏輯保留在推論類別中
        """
        M_dark = self.estimator(I_day)
        return M_dark


class UnsupervisedDegradationLoss(nn.Module):
    def __init__(self,
                 lambda1=10.0,  # 天空 (Sky) 權重拉高
                 lambda2=2.0,   # 平地 (Flat)
                 lambda3=2.0,   # 自然 (Nature)
                 lambda4=10.0,  # 發光體 (Light) 權重拉高
                 lambda5=2.0,   # 干擾物 (Distractor)
                 lambda6=5.0,   # 空間平滑 (Spatial)
                 lambda7=0.1,   # 極暗區防呆 (Dark)
                 scene_mode=1):
        super(UnsupervisedDegradationLoss, self).__init__()
        from pg_d2n.dataset import SCENE_CONFIGS, SCENE_MODE_DICT
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.lambda4 = lambda4
        self.lambda5 = lambda5
        self.lambda6 = lambda6
        self.lambda7 = lambda7
        self.alpha_dark = 0.1
        self.scene_mode = scene_mode
        scene_str = SCENE_MODE_DICT.get(scene_mode, "ALL")
        if scene_str not in SCENE_CONFIGS:
            print(f"Warning: Unknown scene_mode '{scene_mode}', falling back to 'ALL'")
            scene_str = "ALL"
        self.config = SCENE_CONFIGS[scene_str]["dark"]

    def forward(self, M_dark, I_day, gis_masks):
        device = M_dark.device

        M_sky        = gis_masks.get('deg_sky',              torch.zeros_like(M_dark))
        M_flat       = gis_masks.get('deg_flat',             torch.zeros_like(M_dark))
        M_nature     = gis_masks.get('deg_nature',           torch.zeros_like(M_dark))

        # Traffic light dynamically thresholded into bulb and casing
        M_light_base = gis_masks.get('deg_light', torch.zeros_like(M_dark))
        I_day_gray = torch.mean(I_day, dim=1, keepdim=True)
        light_threshold = 0.8
        M_bulb = (M_light_base * (I_day_gray > light_threshold).float()).detach()
        M_casing = (M_light_base * (1.0 - (I_day_gray > light_threshold).float())).detach()

        # Distractors
        M_distractor = gis_masks.get('deg_distractor_final', torch.zeros_like(M_dark))

        # 1. Sky constraint (改用面積正規化)
        L_cg_sky = area_normalized_loss(M_sky, M_dark, 1.0)

        # 2. Flat constraint
        tf_min, tf_max = self.config["theta_flat_range"]
        theta_flat = torch.empty(1).uniform_(tf_min, tf_max).to(device)
        L_cg_flat = area_normalized_loss(M_flat, M_dark, theta_flat)

        # 3. Nature constraint
        tn_min, tn_max = self.config["theta_nature_range"]
        theta_nature = torch.empty(1).uniform_(tn_min, tn_max).to(device)
        L_cg_nature = area_normalized_loss(M_nature, M_dark, theta_nature)

        # 4. Light constraint (Bulb = 0.0, Casing = theta_flat)
        L_light_bulb = area_normalized_loss(M_bulb, M_dark, 0.0)
        L_light_casing = area_normalized_loss(M_casing, M_dark, theta_flat)
        L_light = L_light_bulb + L_light_casing

        # 5. Distractor constraint
        td_min, td_max = self.config["theta_dist_range"]
        theta_dist = torch.empty(1).uniform_(td_min, td_max).to(device)
        L_distractor = area_normalized_loss(M_distractor, M_dark, theta_dist)

        # 6. Spatial constraint (邊緣保留平滑)
        # 物理意義：在原圖平滑處 (grad_I 趨近 0) 強制 M 平滑；在原圖有邊緣處允許 M 產生劇烈變化切割
        grad_M = get_spatial_gradient(M_dark)
        grad_I = get_spatial_gradient(I_day_gray)
        L_spa = torch.mean(grad_M * torch.exp(-10.0 * grad_I))

        # 7. Dark noise suppression
        M_extreme_dark = (I_day_gray < self.alpha_dark).float()
        # 空間互斥：避免 Dark Loss 與其他語義約束在極暗處產生衝突
        M_occupied = torch.clamp(M_sky + M_flat + M_nature + M_light_base, 0.0, 1.0)
        M_extreme_dark = M_extreme_dark * (1.0 - M_occupied)
        L_dark = area_normalized_loss(M_extreme_dark, M_dark, 0.0)

        L_total = (self.lambda1 * L_cg_sky     +
                   self.lambda2 * L_cg_flat    +
                   self.lambda3 * L_cg_nature  +
                   self.lambda4 * L_light      +
                   self.lambda5 * L_distractor +
                   self.lambda6 * L_spa        +
                   self.lambda7 * L_dark)

        loss_dict = {
            'L_total':              L_total.item(),
            'L_cg_sky':             L_cg_sky.item(),
            'L_cg_flat':            L_cg_flat.item(),
            'L_cg_nature':          L_cg_nature.item(),
            'L_light':              L_light.item(),
            'L_distractor':         L_distractor.item(),
            'L_spa':                L_spa.item(),
            'L_dark':               L_dark.item(),
            'sampled_theta_flat':   theta_flat.item(),
            'sampled_theta_nature': theta_nature.item(),
            'sampled_theta_dist':   theta_dist.item()
        }

        return L_total, loss_dict
