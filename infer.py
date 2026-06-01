from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import TestDataset
from src.model_promptir import PromptIR
from src.utils import load_state_dict, tensor_to_uint8_chw


def parse_int_tuple(text: str) -> tuple[int, int, int, int]:
    values = tuple(int(part.strip()) for part in text.split(","))
    if len(values) != 4:
        raise ValueError(f"Expected four comma-separated integers, got: {text}")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PromptIR inference and create pred.npz.")
    parser.add_argument("--data-root", default="data/hw4_realse_dataset")
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="Checkpoint path. Repeat this option to average multiple independently valid models.",
    )
    parser.add_argument("--output", default="submissions/pred.npz")
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--num-blocks", default="2,2,4,4")
    parser.add_argument("--heads", default="1,2,4,8")
    parser.add_argument("--multi-prompt", action="store_true")
    parser.add_argument("--freq-gate", action="store_true")
    parser.add_argument("--naf-refine-blocks", type=int, default=0)
    parser.add_argument("--tta", action="store_true", help="Average identity, hflip, vflip and hvflip outputs.")
    parser.add_argument("--tta-mode", choices=["flip", "d4"], default="flip")
    parser.add_argument("--residual-scale", type=float, default=1.0)
    args = parser.parse_args()
    if not args.checkpoint:
        args.checkpoint = ["checkpoints/promptir_hw4/best.pt"]
    return args


def _predict(model: torch.nn.Module, x: torch.Tensor, use_tta: bool, tta_mode: str = "flip") -> torch.Tensor:
    if not use_tta:
        return model(x)
    preds = [model(x)]
    preds.append(torch.flip(model(torch.flip(x, dims=[3])), dims=[3]))
    preds.append(torch.flip(model(torch.flip(x, dims=[2])), dims=[2]))
    preds.append(torch.flip(model(torch.flip(x, dims=[2, 3])), dims=[2, 3]))
    if tta_mode == "d4":
        for k in (1, 2, 3):
            x_rot = torch.rot90(x, k, dims=(2, 3))
            pred_rot = model(x_rot)
            preds.append(torch.rot90(pred_rot, -k, dims=(2, 3)))
            x_rot_flip = torch.flip(x_rot, dims=[3])
            pred_rot_flip = torch.flip(model(x_rot_flip), dims=[3])
            preds.append(torch.rot90(pred_rot_flip, -k, dims=(2, 3)))
    return torch.stack(preds).mean(dim=0)


def main() -> None:
    args = parse_args()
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

    loader = DataLoader(TestDataset(args.data_root), batch_size=1, shuffle=False)
    restored: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for names, degraded in tqdm(loader, desc="infer"):
            degraded = degraded.to(device)
            with autocast("cuda", enabled=device.type == "cuda"):
                pred = torch.stack(
                    [_predict(model, degraded, args.tta, args.tta_mode) for model in models]
                ).mean(dim=0)
                pred = degraded + args.residual_scale * (pred - degraded)
            restored[names[0]] = tensor_to_uint8_chw(pred[0])

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **restored)
    print(f"saved {len(restored)} images to {out_path}")


if __name__ == "__main__":
    main()
