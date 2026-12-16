import sys
import random
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pg_d2n.dataset import CityscapesDegradationDataset, SCENE_MODE_DICT
from pg_d2n.halo_model import HaloCNN, HaloSourceLoss

def train_pg_d2n_halo(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    base_data_dir = Path("data/Bucket_A_Processed")
    img_dirs = []
    label_dirs = []

    if args.scene_mode == 1:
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
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)

    model     = HaloCNN().to(device)
    criterion = HaloSourceLoss(scene_mode=args.scene_mode).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    epoch_losses    = []
    best_loss       = float('inf')
    patience_counter = 0
    timestamp       = datetime.now().strftime('%Y%m%d_%H%M%S')
    scene_name      = SCENE_MODE_DICT.get(args.scene_mode, "Unknown")

    print(f"Current scene mode: {scene_name} (Code: {args.scene_mode})")
    print(f"Semantic masks enabled: {getattr(args, 'use_semantic_mask', True)}")
    print(f"Starting training PG-D2N Halo Model (Total {args.epochs} Epochs, with Early Stopping)")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0

        for batch_idx, (I_day, gis_masks, filenames) in enumerate(dataloader):
            I_day = I_day.to(device)
            for k, v in gis_masks.items():
                gis_masks[k] = v.to(device)

            Ms = model(I_day)

            optimizer.zero_grad()
            loss, loss_dict = criterion(Ms, I_day, gis_masks)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            if batch_idx > 0 and batch_idx % max(1, len(dataloader) // 5) == 0:
                # Safely format available loss components from the criterion
                tot = loss_dict.get('L_total', 0.0)
                parts = [f"Tot: {tot:.4f}"]
                # preferred order for readability (fall back to any available keys)
                prefer_keys = [
                    'L_car_core', 'L_car_refl', 'L_bulb', 'L_sparse',
                    'L_sky', 'L_flat', 'L_nature', 'L_human', 'L_veh_dark'
                ]
                for k in prefer_keys:
                    if k in loss_dict:
                        # display without the 'L_' prefix for compactness
                        label = k[2:]
                        parts.append(f"{label}: {loss_dict[k]:.4f}")

                # include any other keys not in prefer_keys
                for k, v in loss_dict.items():
                    if k in (['L_total'] + prefer_keys):
                        continue
                    parts.append(f"{k[2:]}: {v:.4f}")

                print(
                    f"   - Epoch [{epoch}/{args.epochs}] Progress [{batch_idx}/{len(dataloader)}] "
                    + "(" + ", ".join(parts) + ")"
                )

        avg_loss = epoch_loss / len(dataloader)
        epoch_losses.append(avg_loss)
        print(f"Epoch {epoch}/{args.epochs} completed | Avg Loss: {avg_loss:.4f}")

        if avg_loss < best_loss - 1e-4:
            best_loss        = avg_loss
            patience_counter = 0
            scene_str        = SCENE_MODE_DICT.get(args.scene_mode, "ALL").replace(' ', '_')
            mask_suffix = "" if getattr(args, 'use_semantic_mask', True) else "_no_semantic"
            best_model_name  = f"pg_d2n_halo_{scene_str}{mask_suffix}_best_{timestamp}.pth"
            best_model_path  = output_dir / best_model_name
            torch.save(model.state_dict(), best_model_path)
            print(f"   Found lower Loss ({best_loss:.4f}), updated best model: {best_model_name}")
        else:
            patience_counter += 1
            print(f"   Loss did not improve (Patience counter: {patience_counter}/{args.patience})")
            if patience_counter >= args.patience:
                print(f"Continuous {args.patience} Epochs without improvement, Early Stopping triggered!")
                break

    print("Training completed!")

    loss_log_path = output_dir / f"pg_d2n_halo_loss_log_{timestamp}.txt"
    with open(loss_log_path, 'w') as f:
        f.write("Epoch, Average_Loss\n")
        for i, l in enumerate(epoch_losses, 1):
            f.write(f"{i}, {l:.6f}\n")
    print(f"Loss log saved to: {loss_log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="訓練 PG-D2N 光暈紋理估算網路 (HaloCNN)")
    parser.add_argument('--output_dir',  type=str,   default="model")
    parser.add_argument('--epochs',      type=int,   default=40)
    parser.add_argument('--patience',    type=int,   default=5)
    parser.add_argument('--batch_size',  type=int,   default=8)
    parser.add_argument('--lr',          type=float, default=1e-4)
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
    args.use_semantic_mask = not args.no_semantic_mask
    train_pg_d2n_halo(args)
