"""Train a dog-breed classifier (transfer learning, ResNet50) on images/<breed>/*.jpg.

Each run gets its own timestamped folder under logs/ and models/, so you can always
tell which run is which and when it started:
  - logs/<run_name>/train.log        -- full console log, mirrored to this file
  - logs/<run_name>/tensorboard/      -- live loss/accuracy curves (view with TensorBoard)
  - logs/latest_run.txt               -- name of the most recently started run
  - models/<run_name>/best.pt         -- checkpoint with the best val accuracy so far
  - models/<run_name>/last.pt         -- checkpoint after the most recent epoch

Usage:
    python train.py --epochs 15 --batch-size 32

While it's running:
    tail -f "logs/<run_name>/train.log"        # watch progress in a terminal
    python -m tensorboard.main --logdir logs   # then open http://localhost:6006
"""
import argparse
import json
import logging
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, models, transforms
from tqdm import tqdm

ROOT = Path(__file__).parent
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=str(ROOT / "images"))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val-split", type=float, default=0.15)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default=None, help="defaults to a timestamp")
    return p.parse_args()


def setup_logging(run_dir: Path):
    run_dir.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("train")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")

    file_handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(fmt)

    log.addHandler(file_handler)
    log.addHandler(console_handler)
    return log


def safe_loader(path):
    from PIL import Image

    with open(path, "rb") as f:
        img = Image.open(f)
        img.load()
        return img.convert("RGB")


def is_valid_image(path):
    try:
        from PIL import Image

        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def build_valid_image_folder(data_dir: str, transform, log):
    """ImageFolder, but drops files that fail to open instead of crashing mid-training."""
    return datasets.ImageFolder(data_dir, transform=transform, loader=safe_loader, is_valid_file=is_valid_image)


def stratified_split(dataset: datasets.ImageFolder, val_split: float, seed: int, log):
    by_class = {}
    for idx, (_, label) in enumerate(dataset.samples):
        by_class.setdefault(label, []).append(idx)

    rng = random.Random(seed)
    train_idx, val_idx = [], []
    singleton_classes = []
    for label, idxs in by_class.items():
        idxs = idxs[:]
        rng.shuffle(idxs)
        if len(idxs) == 1:
            train_idx.extend(idxs)
            singleton_classes.append(dataset.classes[label])
            continue
        n_val = max(1, round(len(idxs) * val_split))
        n_val = min(n_val, len(idxs) - 1)  # always leave >=1 for train
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    if singleton_classes:
        log.warning(
            "%d breed(s) have only 1 image, so they have no validation sample: %s",
            len(singleton_classes), ", ".join(singleton_classes),
        )
    return train_idx, val_idx


def main():
    args = parse_args()
    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = ROOT / "logs" / run_name
    model_dir = ROOT / "models" / run_name
    model_dir.mkdir(parents=True, exist_ok=True)

    log = setup_logging(run_dir)
    (ROOT / "logs" / "latest_run.txt").write_text(run_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("=" * 70)
    log.info("Run: %s", run_name)
    log.info("Device: %s%s", device, f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    log.info("Args: %s", vars(args))
    (run_dir / "run_info.json").write_text(json.dumps({
        "run_name": run_name, "started_at": datetime.now().isoformat(), "args": vars(args),
        "device": str(device),
    }, indent=2))

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(args.img_size * 1.14)),
        transforms.CenterCrop(args.img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    log.info("Scanning %s for images (dropping any unreadable files)...", args.data_dir)
    base_ds = build_valid_image_folder(args.data_dir, None, log)
    num_classes = len(base_ds.classes)
    log.info("Found %d images across %d breeds", len(base_ds.samples), num_classes)

    train_idx, val_idx = stratified_split(base_ds, args.val_split, args.seed, log)

    train_ds_full = build_valid_image_folder(args.data_dir, train_tf, log)
    val_ds_full = build_valid_image_folder(args.data_dir, val_tf, log)
    train_ds = Subset(train_ds_full, train_idx)
    val_ds = Subset(val_ds_full, val_idx)
    log.info("Train: %d images | Val: %d images", len(train_ds), len(val_ds))

    (run_dir / "classes.json").write_text(json.dumps(base_ds.classes, indent=2))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"))
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        running_loss, running_correct, seen = 0.0, 0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]", leave=False)
        for step, (x, y) in enumerate(pbar):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            running_correct += (out.argmax(1) == y).sum().item()
            seen += x.size(0)
            pbar.set_postfix(loss=running_loss / seen, acc=running_correct / seen)

            global_step = (epoch - 1) * len(train_loader) + step
            if step % 20 == 0:
                writer.add_scalar("train/batch_loss", loss.item(), global_step)

        train_loss = running_loss / seen
        train_acc = running_correct / seen

        model.eval()
        val_loss, val_correct, val_seen = 0.0, 0, 0
        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [val]", leave=False):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                out = model(x)
                loss = criterion(out, y)
                val_loss += loss.item() * x.size(0)
                val_correct += (out.argmax(1) == y).sum().item()
                val_seen += x.size(0)
        val_loss /= max(val_seen, 1)
        val_acc = val_correct / max(val_seen, 1)
        scheduler.step()

        writer.add_scalars("loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("accuracy", {"train": train_acc, "val": val_acc}, epoch)
        writer.add_scalar("lr", scheduler.get_last_lr()[0], epoch)
        writer.flush()

        elapsed = time.time() - epoch_start
        log.info(
            "Epoch %d/%d done in %.1fs | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f",
            epoch, args.epochs, elapsed, train_loss, train_acc, val_loss, val_acc,
        )

        torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_acc": val_acc,
                    "classes": base_ds.classes}, model_dir / "last.pt")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_acc": val_acc,
                        "classes": base_ds.classes}, model_dir / "best.pt")
            log.info("  -> new best val_acc=%.4f, saved to %s", val_acc, model_dir / "best.pt")

    writer.close()
    log.info("Training complete. Best val_acc=%.4f. Checkpoints in %s", best_val_acc, model_dir)


if __name__ == "__main__":
    main()
