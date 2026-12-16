"""Render a daytime image or folder using one of the three PG-D2N experts."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from torchvision.utils import save_image

from inference.PGD2NDegradationInference import PGD2NDegradationInference
from inference.PGD2NHaloInference import PGD2NHaloInference
from pg_d2n.config import PRESETS, SCENE_CONFIGS, SCENE_MODE_DICT

ROOT = Path(__file__).resolve().parent
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def load_expert(scene, device, flare_root):
    preset = PRESETS[scene]
    mode = preset["scene_mode"]
    deg = PGD2NDegradationInference(ROOT / preset["dark"], device=device,
                                   scene_mode=mode, save_mask=False, save_heatmap=False)
    halo = PGD2NHaloInference(ROOT / preset["halo"], device=device, flare7k_root=flare_root,
                              save_mask=False, save_heatmap=False)
    deg.load_model()
    halo.load_model()
    loader = halo.flare_loader
    if not loader.scatter_paths or not loader.reflect_paths:
        raise FileNotFoundError(f"Missing Flare7K scattering or reflective templates under {flare_root}")
    loader.scatter_paths.sort()
    loader.reflect_paths.sort()
    return deg, halo, SCENE_CONFIGS[SCENE_MODE_DICT[mode]]["halo"]


def render(image, deg, halo, g, scene_config):
    degraded = deg.inference(image, g=g)
    result = halo.inference({
        "I_day": image, "I_dark": degraded["enhanced"],
        "M_dark": degraded["M_dark"], "g": g,
        "scene_config": scene_config,
    })
    return result["enhanced"]


def process_single_image(source, target, expert, g, device):
    with Image.open(source) as img:
        image = to_tensor(img.convert("RGB")).unsqueeze(0).to(device)
    # HaloCNN has two pooling stages. Extend only unsupported sizes at the edges.
    h, w = image.shape[-2:]
    pad_h, pad_w = max(8 - h, -h % 4), max(8 - w, -w % 4)
    if pad_h or pad_w:
        image = F.pad(image, (0, pad_w, 0, pad_h), mode="replicate")
    deg, halo, scene_config = expert
    result = render(image, deg, halo, g, scene_config)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_image(result[:, :, :h, :w], target)
    print(f"{source} -> {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Image file or folder")
    parser.add_argument("--output", type=Path, required=True, help="Output file or folder")
    parser.add_argument("--scene", required=True, choices=PRESETS)
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--g", type=int, choices=range(1, 5), help="Override the scene level")
    parser.add_argument("--seed", type=int, help="Random seed for the first image")
    parser.add_argument("--flare-root", type=Path, default=ROOT / "assets" / "Flare7K",
                        help="Root of the full Flare7K template pool")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or omit --device.")
    if args.input.is_file():
        if args.output.suffix.lower() not in IMAGE_TYPES or args.output.is_dir():
            parser.error("For a single image, give an output filename ending in .png, .jpg, .jpeg or .bmp.")
        jobs = [(args.input, args.output)]
    elif args.input.is_dir():
        if args.output.is_file() or args.input.resolve() == args.output.resolve():
            parser.error("Choose a separate output directory.")
        files = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
        if not files:
            parser.error("The input directory contains no supported images.")
        jobs = [(p, args.output / (p.stem + ".png")) for p in files]
        if len({out for _, out in jobs}) != len(jobs):
            parser.error("Input filenames share a stem. Use distinct names to avoid overwriting outputs.")
    else:
        parser.error(f"Input not found: {args.input}")
    if any(src.resolve() == dst.resolve() for src, dst in jobs):
        parser.error("Choose a different output path to protect the input.")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    expert = load_expert(args.scene, args.device, args.flare_root)
    g = args.g if args.g is not None else PRESETS[args.scene]["g"]
    for index, (source, target) in enumerate(jobs):
        if args.seed is not None:
            seed = (args.seed + index) % (2**32)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        process_single_image(source, target, expert, g, args.device)


if __name__ == "__main__":
    main()
