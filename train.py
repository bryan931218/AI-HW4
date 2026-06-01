from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import RestorationDataset, collect_pairs, split_pairs
from src.losses import CharbonnierLoss, EdgeLoss
from src.model_promptir import PromptIR
from src.utils import load_state_dict, psnr, save_checkpoint, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PromptIR for HW4.")
    parser.add_argument("--data-root", default="data/hw4_realse_dataset")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["charbonnier", "mse", "mix"], default="charbonnier")
    parser.add_argument("--edge-weight", type=float, default=0.02)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--num-blocks", default="2,2,4,4")
    parser.add_argument("--heads", default="1,2,4,8")
    parser.add_argument("--multi-prompt", action="store_true")
    parser.add_argument("--freq-gate", action="store_true")
    parser.add_argument("--naf-refine-blocks", type=int, default=0)
    parser.add_argument("--rain-repeat", type=int, default=1)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--residual-mix-prob", type=float, default=0.0)
    parser.add_argument("--residual-mix-alpha", type=float, default=0.0)
    parser.add_argument("--out-dir", default="checkpoints/promptir_hw4")
    parser.add_argument("--resume", default="")
    parser.add_argument("--init-checkpoint", default="")
    parser.add_argument("--widen-init", action="store_true")
    return parser.parse_args()


def parse_int_tuple(text: str) -> tuple[int, int, int, int]:
    values = tuple(int(part.strip()) for part in text.split(","))
    if len(values) != 4:
        raise ValueError(f"Expected four comma-separated integers, got: {text}")
    return values


def load_init_weights(model: torch.nn.Module, checkpoint: str, device: torch.device) -> None:
    source = load_state_dict(checkpoint, device)
    target = model.state_dict()
    compatible = {
        name: value
        for name, value in source.items()
        if name in target and value.shape == target[name].shape
    }
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    skipped = len(source) - len(compatible)
    print(
        f"initialized from {checkpoint}: loaded={len(compatible)} "
        f"missing={len(missing)} skipped={skipped} unexpected={len(unexpected)}"
    )


def load_widened_init_weights(model: torch.nn.Module, checkpoint: str, device: torch.device) -> None:
    source = load_state_dict(checkpoint, device)
    merged = {}
    exact = 0
    partial = 0
    copied = 0
    for name, target_value in model.state_dict().items():
        value = target_value.clone()
        source_value = source.get(name)
        if source_value is None or source_value.ndim != target_value.ndim:
            merged[name] = value
            continue
        if source_value.shape == target_value.shape:
            value.copy_(source_value)
            exact += 1
            copied += source_value.numel()
        else:
            slices = tuple(slice(0, min(a, b)) for a, b in zip(source_value.shape, target_value.shape))
            value[slices].copy_(source_value[slices])
            partial += 1
            copied += source_value[slices].numel()
        merged[name] = value
    model.load_state_dict(merged, strict=True)
    print(f"widened init from {checkpoint}: exact={exact} partial={partial} copied_values={copied}")


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    quiet: bool = False,
) -> float:
    model.eval()
    scores = []
    for degraded, clean in tqdm(loader, desc="valid", leave=False, disable=quiet):
        degraded = degraded.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)
        with autocast("cuda", enabled=device.type == "cuda"):
            pred = model(degraded)
        for p, y in zip(pred, clean, strict=True):
            scores.append(psnr(p.unsqueeze(0), y.unsqueeze(0)))
    return float(sum(scores) / len(scores))


@torch.no_grad()
def validate_by_kind(
    model: torch.nn.Module,
    pairs,
    data_root: str,
    device: torch.device,
    quiet: bool = False,
) -> tuple[float, float, float]:
    loader = DataLoader(
        RestorationDataset(pairs, crop_size=None, augment=False),
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    model.eval()
    scores = {"rain": [], "snow": []}
    for item, (degraded, clean) in tqdm(
        zip(pairs, loader, strict=True),
        total=len(pairs),
        desc="valid",
        leave=False,
        disable=quiet,
    ):
        degraded = degraded.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)
        with autocast("cuda", enabled=device.type == "cuda"):
            pred = model(degraded)
        scores[item.kind].append(psnr(pred, clean))
    rain = float(sum(scores["rain"]) / len(scores["rain"]))
    snow = float(sum(scores["snow"]) / len(scores["snow"]))
    return (rain + snow) / 2.0, rain, snow


def update_ema(model: torch.nn.Module, ema_model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        model_state = model.state_dict()
        for name, ema_value in ema_model.state_dict().items():
            ema_value.copy_(ema_value * decay + model_state[name] * (1.0 - decay))


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = collect_pairs(args.data_root)
    train_pairs, val_pairs = split_pairs(pairs, args.val_ratio, args.seed)
    if args.rain_repeat > 1:
        rain_pairs = [pair for pair in train_pairs if pair.kind == "rain"]
        train_pairs = train_pairs + rain_pairs * (args.rain_repeat - 1)
    train_set = RestorationDataset(
        train_pairs,
        crop_size=args.crop_size,
        augment=True,
        residual_mix_prob=args.residual_mix_prob,
        residual_mix_alpha=args.residual_mix_alpha,
    )
    val_set = RestorationDataset(val_pairs, crop_size=None, augment=False)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
        pin_memory=True,
    )

    num_blocks = parse_int_tuple(args.num_blocks)
    heads = parse_int_tuple(args.heads)
    model = PromptIR(
        dim=args.dim,
        num_blocks=num_blocks,
        heads=heads,
        multi_prompt=args.multi_prompt,
        freq_gate=args.freq_gate,
        naf_refine_blocks=args.naf_refine_blocks,
    ).to(device)
    ema_model = PromptIR(
        dim=args.dim,
        num_blocks=num_blocks,
        heads=heads,
        multi_prompt=args.multi_prompt,
        freq_gate=args.freq_gate,
        naf_refine_blocks=args.naf_refine_blocks,
    ).to(device)
    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs * len(train_loader),
        eta_min=args.lr * 0.02,
    )
    scaler = GradScaler("cuda", enabled=device.type == "cuda")
    pixel_loss = CharbonnierLoss()
    edge_loss = EdgeLoss().to(device)
    start_epoch = 1
    best_psnr = -1.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        if "ema_model" in ckpt:
            ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_psnr = float(ckpt.get("best_psnr", best_psnr))
    elif args.init_checkpoint:
        if args.widen_init:
            load_widened_init_weights(model, args.init_checkpoint, device)
        else:
            load_init_weights(model, args.init_checkpoint, device)
        ema_model.load_state_dict(model.state_dict())

    log_path = out_dir / "train_log.csv"
    if start_epoch == 1:
        with log_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_psnr", "lr", "rain_psnr", "snow_psnr"])

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", disable=args.quiet)
        optimizer.zero_grad(set_to_none=True)
        for step, (degraded, clean) in enumerate(progress, start=1):
            degraded = degraded.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            with autocast("cuda", enabled=device.type == "cuda"):
                pred = model(degraded)
                if args.loss == "mse":
                    base_loss = torch.nn.functional.mse_loss(pred, clean)
                elif args.loss == "mix":
                    base_loss = 0.5 * pixel_loss(pred, clean) + 0.5 * torch.nn.functional.mse_loss(pred, clean)
                else:
                    base_loss = pixel_loss(pred, clean)
                loss = base_loss + args.edge_weight * edge_loss(pred, clean)
                scaled_loss = loss / args.accum_steps
            scaler.scale(scaled_loss).backward()
            if step % args.accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if args.ema_decay > 0:
                    update_ema(model, ema_model, args.ema_decay)
                scheduler.step()
            running += loss.item()
            if not args.quiet:
                progress.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        train_loss = running / len(train_loader)
        eval_model = ema_model if args.ema_decay > 0 else model
        should_validate = bool(val_pairs) and (epoch == args.epochs or epoch % args.val_every == 0)
        if should_validate:
            val_psnr, rain_psnr, snow_psnr = validate_by_kind(
                eval_model, val_pairs, args.data_root, device, args.quiet
            )
        else:
            val_psnr, rain_psnr, snow_psnr = best_psnr, -1.0, -1.0
        lr = scheduler.get_last_lr()[0]
        with log_path.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                f"{train_loss:.6f}",
                f"{val_psnr:.4f}",
                f"{lr:.8f}",
                f"{rain_psnr:.4f}",
                f"{snow_psnr:.4f}",
            ])

        payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_psnr": max(best_psnr, val_psnr),
            "args": vars(args),
        }
        save_checkpoint(out_dir / "last.pt", **payload)
        if (not val_pairs and epoch == args.epochs) or val_psnr > best_psnr:
            best_psnr = val_psnr
            save_checkpoint(out_dir / "best.pt", **payload)
        if args.save_every > 0 and epoch % args.save_every == 0:
            save_checkpoint(out_dir / f"epoch_{epoch:04d}.pt", **payload)
        print(
            f"epoch={epoch} train_loss={train_loss:.5f} val_psnr={val_psnr:.3f} "
            f"rain={rain_psnr:.3f} snow={snow_psnr:.3f} best={best_psnr:.3f}"
        )


if __name__ == "__main__":
    main()
