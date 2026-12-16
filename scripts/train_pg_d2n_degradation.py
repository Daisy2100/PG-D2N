import sys
import random
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

# 添加專案根目錄到 PYTHONPATH
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 引入我們設計的模型與資料集
from pg_d2n.dark_model import PhysicalDegradationPipeline, UnsupervisedDegradationLoss
from pg_d2n.dataset import CityscapesDegradationDataset, SCENE_MODE_DICT

def train_pg_d2n(args):
    """
    PG-D2N - 第一階段：離線合成 (CNN物理退化模型訓練)
    使用 BDD100K 語意遮罩與原圖進行訓練，產出 M_dark 降光預測權重
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. 初始化資料集 DataLoader
    img_dirs = []
    label_dirs = []

    # 如果用戶指定了單個 img_dir 和 label_dir，使用那些
    if args.img_dir and args.label_dir:
        img_dirs.append(Path(args.img_dir))
        label_dirs.append(Path(args.label_dir))
        print(f"Using custom image directory: {args.img_dir}")
        print(f"Using custom label directory: {args.label_dir}")
    else:
        # 否則使用預設的 Bucket A 多場景邏輯
        base_data_dir = Path("data/Bucket_A_Processed")

        if args.scene_mode == 1:  # ALL
            scenes = ["City_Street", "Highway", "Residential"]
            for s in scenes:
                img_dirs.append(base_data_dir / s / "images")
                label_dirs.append(base_data_dir / s / "labels")
        else:
            scene_name_map = {2: "City_Street", 3: "Highway", 4: "Residential"}
            s_folder = scene_name_map.get(args.scene_mode)
            img_dirs.append(base_data_dir / s_folder / "images")
            label_dirs.append(base_data_dir / s_folder / "labels")

        print(f"Data root directory: {base_data_dir}")
    dataset = CityscapesDegradationDataset(img_dirs, label_dirs, target_size=(256, 128), use_semantic_mask=getattr(args, 'use_semantic_mask', True))
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")

    # 2. 初始化模型與損失函數
    model = PhysicalDegradationPipeline().to(device)
    criterion = UnsupervisedDegradationLoss(scene_mode=args.scene_mode).to(device)

    # 3. 最佳化器 (Optimizer)
    # 取原著 PWGCM 相同的輕量收斂 LR: 1e-4
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

    # 4. 確保輸出目錄存在
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 為了記錄每個 epoch 的 loss
    epoch_losses = []
    best_loss = float('inf')
    patience_counter = 0

    # 建立目前執行的時間戳記，與 PWGCM 標準對齊，例如 20251215_222004
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    scene_name = SCENE_MODE_DICT.get(args.scene_mode, "Unknown")
    print(f"Current scene mode: {scene_name} (Code: {args.scene_mode})")
    use_mask = getattr(args, 'use_semantic_mask', True)
    print(f"Semantic masks enabled: {use_mask}")
    print(f"Starting training PG-D2N Physical Degradation Model (Total {args.epochs} Epochs, with Early Stopping)")

    # 5. 訓練迴圈
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0

        for batch_idx, (I_day, gis_masks, filenames) in enumerate(dataloader):
            I_day = I_day.to(device)

            # 將遮罩搬移至 GPU
            for k, v in gis_masks.items():
                gis_masks[k] = v.to(device)

            # --- 動態擷取「真實干擾光源」(Distractor Lights) ---
            # 將 I_day 轉為灰階，若大於閾值 alpha且屬於車輛/交通標誌，則判定為真實光源
            I_day_gray = torch.mean(I_day, dim=1, keepdim=True)
            # 建立二值遮罩 (高光閾值: alpha_bright 預設為 0.8)
            bright_mask = (I_day_gray > args.alpha_bright).float()

            # 💡 論文中的公式：M_distractor = M_distractor_candidate ∩ M_bright
            # 將 deg_distractor_candidate (車輛與交通標誌) 當作候選光源
            M_distractor_candidate = (gis_masks['deg_distractor_candidate'] > 0).float()
            gis_masks['deg_distractor_final'] = M_distractor_candidate * bright_mask

            # 前向傳播
            optimizer.zero_grad()
            M_dark = model(I_day)  # model 現在僅返回 M_dark

            # 計算 Loss
            loss, loss_dict = criterion(M_dark, I_day, gis_masks)

            # 反向傳播
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            if batch_idx > 0 and batch_idx % max(1, len(dataloader) // 5) == 0:
                print(f"   - Epoch [{epoch}/{args.epochs}] Progress [{batch_idx}/{len(dataloader)}] "
                      f"Tot_Loss: {loss_dict['L_total']:.4f} "
                      f"(Sky: {loss_dict['L_cg_sky']:.4f}, Flat: {loss_dict['L_cg_flat']:.4f}, "
                      f"Nature: {loss_dict['L_cg_nature']:.4f}, Light: {loss_dict['L_light']:.4f}, "
                      f"Dark: {loss_dict['L_dark']:.4f}, Spa: {loss_dict['L_spa']:.4f})")

        avg_loss = epoch_loss / len(dataloader)
        epoch_losses.append(avg_loss)
        print(f"Epoch {epoch}/{args.epochs} completed | Avg Loss: {avg_loss:.4f} | "
              f"theta_flat: {loss_dict['sampled_theta_flat']:.2f} | "
              f"theta_nature: {loss_dict['sampled_theta_nature']:.2f}")


        # 提早撤退 (Early Stopping) 機制與最佳模型儲存
        if avg_loss < best_loss - 1e-4:
            best_loss = avg_loss
            patience_counter = 0
            # 以當前時間戳記與 _best 標示覆蓋儲存最佳模型
            scene_str = SCENE_MODE_DICT.get(args.scene_mode, "ALL").replace(' ', '_')
            mask_suffix = "" if getattr(args, 'use_semantic_mask', True) else "_no_semantic"
            best_model_name = f"pg_d2n_degradation_{scene_str}{mask_suffix}_best_{timestamp}.pth"
            best_model_path = output_dir / best_model_name
            torch.save(model.state_dict(), best_model_path)
            print(f"   Found lower Loss ({best_loss:.4f}), updated best model: {best_model_name}")
        else:
            patience_counter += 1
            print(f"   Loss did not improve (Patience counter: {patience_counter}/{args.patience})")

            if patience_counter >= args.patience:
                print(f"Continuous {args.patience} Epochs without improvement, Early Stopping triggered!")
                break

    print("Training completed!")

    # 儲存 Loss 紀錄曲線 csv 或是 txt，檔名也加上時間戳記以防覆蓋
    loss_log_path = output_dir / f"pg_d2n_degradation_loss_log_{timestamp}.txt"
    with open(loss_log_path, 'w') as f:
        f.write("Epoch, Average_Loss\n")
        for i, l in enumerate(epoch_losses, 1):
            f.write(f"{i}, {l:.6f}\n")
    print(f"Loss log saved to: {loss_log_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="訓練 PG-D2N 物理退化估算網路")
    parser.add_argument('--img_dir', type=str, default="", help="自訂圖片目錄（留空時使用 Bucket A 多場景邏輯）")
    parser.add_argument('--label_dir', type=str, default="", help="自訂標籤目錄（留空時使用 Bucket A 多場景邏輯）")
    parser.add_argument('--output_dir', type=str, default="model", help="模型儲存路徑")

    # 預設 Epoch 到 40，並搭配 Early Stopping 提早撤退
    parser.add_argument('--epochs', type=int, default=40, help="最高訓練迭代次數")
    parser.add_argument('--patience', type=int, default=5, help="Early Stopping 的容忍 Epoch 數 (預設 5)")
    parser.add_argument('--batch_size', type=int, default=8, help="Batch Size (若顯存不足請設為 1 或 2)")
    parser.add_argument('--alpha_bright', type=float, default=0.8, help="提取真實干擾光 (車燈等) 的高光亮度閾值")
    parser.add_argument('--scene_mode', type=int, required=True, choices=[1, 2, 3, 4],
                        help="1: Shared, 2: City Street, 3: Highway, 4: Residential")
    parser.add_argument('--no_semantic_mask', action='store_true', help="Disable semantic masks for ablation (default: enabled)")

    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers (0 for a single process)")
    args = parser.parse_args()
    if args.scene_mode == 1:
        # Original shared training seed, reset for each branch.
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
    # 將 no_semantic_mask 轉成更直覺的 use_semantic_mask 傳入 dataset
    args.use_semantic_mask = not args.no_semantic_mask
    train_pg_d2n(args)
