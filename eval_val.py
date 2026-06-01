from __future__ import annotations

import argparse

import torch
from torch.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from infer import _predict, parse_int_tuple
from src.data import RestorationDataset, collect_pairs, split_pairs
from src.model_promptir import PromptIR
from src.utils import load_state_dict, psnr, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PromptIR checkpoints on the held-out HW4 validation split.")
    parser.add_argument("--data-root", default="data/hw4_realse_dataset")
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--num-blocks", default="2,2,4,4")
    parser.add_argument("--heads", default="1,2,4,8")
    parser.add_argument("--multi-prompt", action="store_true")
    parser.add_argument("--freq-gate", action="store_true")
    parser.add_argument("--naf-refine-blocks", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tta-mode", choices=["flip", "d4"], default="flip")
    parser.add_argument("--residual-scale", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_blocks = parse_int_tuple(args.num_blocks)
    heads = parse_int_tuple(args.heads)

    models = []
    for checkpoint in args.checkpoint:
        model = PromptIR(
            dim=args.dim,
            num_blocks=num_blocks,
            heads=heads,
            multi_prompt=args.multi_prompt,
            freq_gate=args.freq_gate,
            naf_refine_blocks=args.naf_refine_blocks,
        ).to(device)
        model.load_state_dict(load_state_dict(checkpoint, device), strict=True)
        model.eval()
        models.append(model)

    _, val_pairs = split_pairs(collect_pairs(args.data_root), args.val_ratio, args.seed)
    loader = DataLoader(
        RestorationDataset(val_pairs, crop_size=None, augment=False),
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    scores = {"rain": [], "snow": []}
    with torch.no_grad():
        for item, (degraded, clean) in tqdm(zip(val_pairs, loader, strict=True), total=len(val_pairs), desc="eval"):
            degraded = degraded.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            with autocast("cuda", enabled=device.type == "cuda"):
                pred = torch.stack(
                    [_predict(model, degraded, args.tta, args.tta_mode) for model in models]
                ).mean(dim=0)
                pred = degraded + args.residual_scale * (pred - degraded)
            scores[item.kind].append(psnr(pred, clean))

    rain = sum(scores["rain"]) / len(scores["rain"])
    snow = sum(scores["snow"]) / len(scores["snow"])
    print(f"val_psnr={(rain + snow) / 2.0:.4f} rain={rain:.4f} snow={snow:.4f}")


if __name__ == "__main__":
    main()
