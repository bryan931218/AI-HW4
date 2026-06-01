from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


@dataclass(frozen=True)
class PairItem:
    degraded: Path
    clean: Path
    kind: str
    index: int


def collect_pairs(root: str | Path) -> list[PairItem]:
    root = Path(root)
    degraded_dir = root / "train" / "degraded"
    clean_dir = root / "train" / "clean"
    pairs: list[PairItem] = []
    for degraded in sorted(degraded_dir.glob("*.png")):
        kind, number = degraded.stem.split("-")
        index = int(number)
        clean = clean_dir / f"{kind}_clean-{index}.png"
        if not clean.exists():
            raise FileNotFoundError(f"Missing clean image for {degraded.name}: {clean}")
        pairs.append(PairItem(degraded=degraded, clean=clean, kind=kind, index=index))
    return pairs


def split_pairs(
    pairs: list[PairItem],
    val_ratio: float,
    seed: int,
) -> tuple[list[PairItem], list[PairItem]]:
    if val_ratio <= 0:
        return pairs, []
    rng = random.Random(seed)
    rain = [p for p in pairs if p.kind == "rain"]
    snow = [p for p in pairs if p.kind == "snow"]
    rng.shuffle(rain)
    rng.shuffle(snow)
    rain_val = max(1, int(round(len(rain) * val_ratio)))
    snow_val = max(1, int(round(len(snow) * val_ratio)))
    val = rain[:rain_val] + snow[:snow_val]
    train = rain[rain_val:] + snow[snow_val:]
    rng.shuffle(train)
    val.sort(key=lambda p: (p.kind, p.index))
    return train, val


class RestorationDataset(Dataset):
    def __init__(
        self,
        pairs: list[PairItem],
        crop_size: int | None = 128,
        augment: bool = True,
        residual_mix_prob: float = 0.0,
        residual_mix_alpha: float = 1.0,
    ) -> None:
        self.pairs = pairs
        self.crop_size = crop_size
        self.augment = augment
        self.residual_mix_prob = residual_mix_prob
        self.residual_mix_alpha = residual_mix_alpha
        self.by_kind = {
            "rain": [pair for pair in pairs if pair.kind == "rain"],
            "snow": [pair for pair in pairs if pair.kind == "snow"],
        }

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.pairs[idx]
        degraded = TF.to_tensor(Image.open(item.degraded).convert("RGB"))
        clean = TF.to_tensor(Image.open(item.clean).convert("RGB"))

        if self.residual_mix_prob > 0 and random.random() < self.residual_mix_prob:
            source = random.choice(self.by_kind[item.kind])
            source_degraded = TF.to_tensor(Image.open(source.degraded).convert("RGB"))
            source_clean = TF.to_tensor(Image.open(source.clean).convert("RGB"))
            scale = random.uniform(1.0 - self.residual_mix_alpha, 1.0 + self.residual_mix_alpha)
            residual = (source_degraded - source_clean) * scale
            degraded = (clean + residual).clamp(0.0, 1.0)

        if self.crop_size is not None:
            _, h, w = degraded.shape
            crop = min(self.crop_size, h, w)
            top = random.randint(0, h - crop)
            left = random.randint(0, w - crop)
            degraded = degraded[:, top : top + crop, left : left + crop]
            clean = clean[:, top : top + crop, left : left + crop]

        if self.augment:
            if random.random() < 0.5:
                degraded = TF.hflip(degraded)
                clean = TF.hflip(clean)
            if random.random() < 0.5:
                degraded = TF.vflip(degraded)
                clean = TF.vflip(clean)
            k = random.randint(0, 3)
            if k:
                degraded = torch.rot90(degraded, k, dims=(1, 2))
                clean = torch.rot90(clean, k, dims=(1, 2))

        return degraded, clean


class TestDataset(Dataset):
    def __init__(self, root: str | Path) -> None:
        self.files = sorted(
            (Path(root) / "test" / "degraded").glob("*.png"),
            key=lambda path: int(path.stem),
        )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[str, torch.Tensor]:
        path = self.files[idx]
        return path.name, TF.to_tensor(Image.open(path).convert("RGB"))
