from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from data import PairedEnvMapDataset
from model import EnvMapStudent, hdr_log_loss


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="CSV with input,target columns")
    source.add_argument("--input-dir", type=Path, help="Original RGB images; use with --target-dir")
    p.add_argument("--target-dir", type=Path, help="DiffusionLight-Turbo native_exr directory")
    p.add_argument("--output", type=Path, default=Path("runs/envmap_student"))
    p.add_argument("--input-size", type=int, default=256)
    p.add_argument("--map-height", type=int, default=256)
    p.add_argument("--map-width", type=int, default=512)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pretrained-encoder", action="store_true", help="Use torchvision ImageNet weights")
    p.add_argument("--amp", action="store_true", help="Use mixed precision on CUDA")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_dir and not args.target_dir:
        raise SystemExit("--target-dir is required with --input-dir")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    dataset = PairedEnvMapDataset(
        input_dir=args.input_dir,
        target_dir=args.target_dir,
        manifest=args.manifest,
        input_size=args.input_size,
        map_height=args.map_height,
        map_width=args.map_width,
    )
    n_val = max(1, round(len(dataset) * args.val_fraction)) if len(dataset) > 1 else 0
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    ) if n_val else None

    model = EnvMapStudent(args.map_height, args.map_width, args.pretrained_encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    best_val = float("inf")
    metrics_path = args.output / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss"])

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for images, targets in tqdm(train_loader, desc=f"train {epoch}/{args.epochs}"):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                predictions = model(images)
                loss = hdr_log_loss(predictions, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach().item() * images.shape[0]
            count += images.shape[0]
        train_loss = total / max(count, 1)

        val_loss = float("nan")
        if val_loader:
            model.eval()
            val_total = 0.0
            val_count = 0
            with torch.no_grad():
                for images, targets in tqdm(val_loader, desc="validation"):
                    images = images.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)
                    with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                        loss = hdr_log_loss(model(images), targets)
                    val_total += loss.item() * images.shape[0]
                    val_count += images.shape[0]
            val_loss = val_total / max(val_count, 1)

        with metrics_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss])
        checkpoint = {
            "model": model.state_dict(),
            "model_config": {"map_height": args.map_height, "map_width": args.map_width},
            "input_size": args.input_size,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "args": vars(args),
        }
        torch.save(checkpoint, args.output / "last.pt")
        score = val_loss if val_loader else train_loss
        if score < best_val:
            best_val = score
            torch.save(checkpoint, args.output / "best.pt")
        print(f"epoch={epoch} train={train_loss:.5f} val={val_loss:.5f}")


if __name__ == "__main__":
    main()
