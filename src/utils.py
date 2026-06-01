from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.clamp(0.0, 1.0)
    mse = F.mse_loss(pred, target, reduction="mean").item()
    if mse <= 0.0:
        return 99.0
    return 20.0 * math.log10(1.0 / math.sqrt(mse))


def save_checkpoint(path: str | Path, **payload: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def tensor_to_uint8_chw(x: torch.Tensor) -> np.ndarray:
    x = x.detach().float().cpu().clamp(0.0, 1.0)
    x = (x * 255.0).round().to(torch.uint8)
    return x.numpy()


def load_state_dict(path: str | Path, device: torch.device) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location=device)
    args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    uses_ema = float(args.get("ema_decay", 0.0) or 0.0) > 0.0
    if isinstance(ckpt, dict) and uses_ema and "ema_model" in ckpt:
        return ckpt["ema_model"]
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"]
    return ckpt
