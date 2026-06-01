from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate pred.npz and zip it for CodaBench.")
    parser.add_argument("--pred", default="submissions/pred.npz")
    parser.add_argument("--zip", default="submissions/pred.zip")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_path = Path(args.pred)
    archive_path = Path(args.zip)
    data = np.load(pred_path)
    expected = [f"{i}.png" for i in range(100)]
    if sorted(data.files, key=lambda x: int(x.split(".")[0])) != expected:
        raise ValueError("pred.npz must contain exactly keys 0.png ... 99.png")
    for key in expected:
        arr = data[key]
        if arr.shape != (3, 256, 256) or arr.dtype != np.uint8:
            raise ValueError(f"{key}: expected uint8 shape (3,256,256), got {arr.dtype} {arr.shape}")

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(pred_path, arcname="pred.npz")
    print(f"wrote {archive_path}")


if __name__ == "__main__":
    main()
