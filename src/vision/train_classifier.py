"""Modern 13-class chess piece classifier trainer (ConvNeXt-Tiny / EfficientNetV2-S / ResNet50).

Designed for the RTX 4070 + ESP32-S3-CAM v2 dataset (datasets/v2_esp32s3/labels.csv):
  - Zero-leakage capture-level train/val split (entire shots held out for validation)
  - Tempered inverse-sqrt class weights + Label Smoothing (0.05) to balance Kings/Queens vs Empty
  - Strong photometric & geometric augmentations (lighting, off-center shifts, rotations, RandomErasing)
  - Mixed-precision AMP FP16 + AdamW + CosineAnnealingLR
  - Atomic checkpoint save with full metadata (arch, img_size, crop_pad_px, classes, val_acc)

Usage:
    python -m src.vision.train_classifier
    python -m src.vision.train_classifier --arch efficientnet_v2_s --epochs 30
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.vision.piece_classifier import (
    CLASSES,
    CLASS_TO_IDX,
    DEFAULT_CROP_PAD_PX,
    DEFAULT_IMG_SIZE,
    DEFAULT_MODEL_PATH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PIECE_SHORT,
    build_backbone,
    make_eval_transform,
)

DEFAULT_DATASET_DIR = os.path.join(_ROOT_DIR, "datasets", "v2_esp32s3")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_samples(dataset_dir: str) -> tuple[list[tuple[str, int, str]], int]:
    csv_path = os.path.join(dataset_dir, "labels.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset CSV non trovato: {csv_path}\n"
            f"Raccogli prima almeno 10-20 scatti con: python -m src.vision.collect_dataset --source http://<IP>/"
        )

    samples: list[tuple[str, int, str]] = []
    crop_pad_px = DEFAULT_CROP_PAD_PX
    pad_checked = False

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel = row["rel_path"].strip()
            lbl = row["label"].strip()
            cap_id = row.get("capture_id", os.path.dirname(rel)).strip()
            if lbl not in CLASS_TO_IDX:
                continue
            full_path = os.path.join(dataset_dir, rel)
            if os.path.exists(full_path):
                samples.append((full_path, CLASS_TO_IDX[lbl], cap_id))
                if not pad_checked:
                    meta_p = os.path.join(dataset_dir, cap_id, "meta.json")
                    if os.path.exists(meta_p):
                        try:
                            with open(meta_p, "r", encoding="utf-8") as mf:
                                crop_pad_px = int(json.load(mf).get("crop_pad_px", DEFAULT_CROP_PAD_PX))
                        except Exception:
                            pass
                    pad_checked = True
    return samples, crop_pad_px


def split_by_capture(
    samples: list[tuple[str, int, str]], val_ratio: float, seed: int
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Stratified capture-level split: holds out ~val_ratio of captures PER dominant piece class (zero leakage!)."""
    rng = random.Random(seed)
    by_cap: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for path, lbl, cap_id in samples:
        by_cap[cap_id].append((path, lbl))

    empty_idx = CLASS_TO_IDX["empty"]
    caps_by_group: dict[int, list[str]] = defaultdict(list)
    for cid, items in sorted(by_cap.items()):
        non_empty = [lbl for _, lbl in items if lbl != empty_idx]
        dom = Counter(non_empty).most_common(1)[0][0] if non_empty else empty_idx
        caps_by_group[dom].append(cid)

    val_caps: set[str] = set()
    for _, cids in sorted(caps_by_group.items()):
        rng.shuffle(cids)
        if len(cids) >= 2:
            n_val = max(1, int(round(len(cids) * val_ratio)))
            val_caps.update(cids[:n_val])

    if val_caps:
        train_items, val_items = [], []
        for cid, items in by_cap.items():
            if cid in val_caps:
                val_items.extend(items)
            else:
                train_items.extend(items)
        rng.shuffle(train_items)
        rng.shuffle(val_items)
        print(
            f"[SPLIT] Stratified group-by-capture: {len(by_cap) - len(val_caps)} scatti train ({len(train_items)} celle) | "
            f"{len(val_caps)} scatti val ({len(val_items)} celle)"
        )
        return train_items, val_items

    # Fallback: stratified cell split when dataset has very few captures
    by_cls: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for path, lbl, _ in samples:
        by_cls[lbl].append((path, lbl))
    train_items, val_items = [], []
    for _, items in sorted(by_cls.items()):
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) > 1 else 0
        val_items.extend(items[:n_val])
        train_items.extend(items[n_val:])
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    print(f"[SPLIT] Stratified fallback: {len(train_items)} train | {len(val_items)} val")
    return train_items, val_items


class CellDataset(Dataset):
    """PyTorch Dataset of cropped chessboard cells.

    Because our crops are tiny (136x136 RGB ~55 KB each), pre-loading them into RAM once
    eliminates repeated OneDrive/disk I/O and Windows multiprocessing spawn overhead,
    making multi-epoch training on GPU ~5-10x faster.
    """

    def __init__(self, samples: list[tuple[str, int]], transform: transforms.Compose, cache_in_ram: bool = True):
        self.samples = samples
        self.transform = transform
        self.cache: list[Image.Image] | None = None
        if cache_in_ram:
            self.cache = []
            for path, _ in samples:
                with Image.open(path) as img:
                    self.cache.append(img.convert("RGB").copy())

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        if self.cache is not None:
            return self.transform(self.cache[idx]), label
        with Image.open(path) as img:
            return self.transform(img.convert("RGB")), label


def safe_torch_save(obj: dict, path: str, retries: int = 8, delay: float = 0.5) -> None:
    """Atomically write a checkpoint via a temp file + os.replace (immune to OneDrive sync locks)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    for attempt in range(1, retries + 1):
        try:
            torch.save(obj, tmp_path)
            os.replace(tmp_path, path)
            return
        except (PermissionError, RuntimeError, OSError) as exc:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            if attempt == retries:
                raise RuntimeError(f"Impossibile salvare {path}: {exc}") from exc
            time.sleep(delay)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[list[int]], list[tuple[str, int, int]]]:
    """Evaluate model in inference mode (no gradients, fixed BatchNorm/LayerNorm stats).

    Returns (mean_loss, accuracy, confusion_matrix_13x13, list_of_misclassified_samples).
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    n_cls = len(CLASSES)
    conf = [[0] * n_cls for _ in range(n_cls)]
    errors: list[tuple[str, int, int]] = []
    ds_samples = loader.dataset.samples
    offset = 0

    with torch.no_grad():
        for images, labels in loader:
            bs = images.size(0)
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, labels)
            else:
                logits = model(images)
                loss = criterion(logits, labels)

            total_loss += float(loss.item()) * bs
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += bs

            for i in range(bs):
                t = int(labels[i].item())
                p = int(preds[i].item())
                conf[t][p] += 1
                if t != p:
                    errors.append((ds_samples[offset + i][0], t, p))
            offset += bs

    return total_loss / max(1, total), correct / max(1, total), conf, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Train modern ChessBot 13-class piece classifier")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_DIR, help="Cartella dataset v2 (default: datasets/v2_esp32s3)")
    parser.add_argument("--arch", default="convnext_tiny", choices=["convnext_tiny", "efficientnet_v2_s", "resnet50", "resnet18"])
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE, help="Risoluzione input rete (default: 160)")
    parser.add_argument("--epochs", type=int, default=28, help="Numero epoche (default: 28)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate iniziale (default: 2e-4)")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Quota validazione (default: 0.20)")
    parser.add_argument("--out", default=DEFAULT_MODEL_PATH, help="Percorso salvataggio modello .pth")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== ChessBot Classifier Trainer ({args.arch}) ===")
    print(f"Device: {device} ({dev_name}) | img_size={args.img_size} | epochs={args.epochs}")

    samples, crop_pad_px = load_samples(args.dataset)
    if len(samples) < 64:
        raise RuntimeError(f"Troppi pochi campioni ({len(samples)}). Acquisisci almeno 5-10 scatti prima di allenare.")

    counts = Counter(lbl for _, lbl, _ in samples)
    print(f"Campioni totali: {len(samples)} (crop_pad_px={crop_pad_px})")
    print("  " + " | ".join(f"{PIECE_SHORT[CLASSES[i]]}:{counts.get(i, 0)}" for i in range(len(CLASSES))))

    train_items, val_items = split_by_capture(samples, args.val_ratio, args.seed)

    train_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=25),
        transforms.RandomAffine(degrees=0, translate=(0.10, 0.10), scale=(0.88, 1.12), shear=6),
        transforms.ColorJitter(brightness=0.40, contrast=0.35, saturation=0.25, hue=0.04),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.20),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.20, scale=(0.02, 0.14)),
    ])
    val_tf = make_eval_transform(args.img_size)

    # Pre-cache all cell images into RAM so GPU stays saturated without Windows DataLoader spawn overhead
    train_ds = CellDataset(train_items, train_tf, cache_in_ram=True)
    val_ds = CellDataset(val_items, val_tf, cache_in_ram=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    # Tempered inverse-sqrt class weights so rare classes (Kings/Queens) have strong signal,
    # while keeping 'empty' weight >= 0.90 so the model never hallucinates pieces on unseen empty squares!
    tr_cnt = Counter(lbl for _, lbl in train_items)
    raw_w = [1.0 / math.sqrt(max(1, tr_cnt.get(i, 1))) for i in range(len(CLASSES))]
    mean_w = sum(raw_w) / len(raw_w)
    norm_w = [w / mean_w for w in raw_w]
    empty_idx = CLASS_TO_IDX["empty"]
    norm_w[empty_idx] = max(norm_w[empty_idx], 0.90)
    class_weights = torch.tensor(norm_w, dtype=torch.float32, device=device)

    # Load ImageNet-pretrained backbone and replace final classification head for 13 chess classes
    model = build_backbone(args.arch, len(CLASSES), pretrained=True).to(device)
    # Label smoothing (0.05) prevents overconfident logits and improves generalization on new lighting
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    # AdamW decouples weight decay from adaptive gradients (standard optimizer for ConvNeXt/ViTs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    # Cosine annealing smoothly decays learning rate from `lr` down to `2% * lr` over all epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.02)
    # GradScaler prevents float16 underflow during mixed-precision (AMP) backpropagation on CUDA GPUs
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc = -1.0
    best_conf: list[list[int]] = []
    best_errors: list[tuple[str, int, int]] = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_ok = 0
        tr_tot = 0
        t_ep = time.time()

        for images, labels in train_loader:
            bs = images.size(0)
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

            tr_loss += float(loss.item()) * bs
            tr_ok += int((logits.argmax(dim=1) == labels).sum().item())
            tr_tot += bs

        scheduler.step()
        val_loss, val_acc, conf, errors = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t_ep
        mark = ""
        if val_acc >= best_acc:
            best_acc = val_acc
            best_conf = conf
            best_errors = errors
            safe_torch_save({
                "arch": args.arch,
                "classes": CLASSES,
                "img_size": args.img_size,
                "crop_pad_px": crop_pad_px,
                "val_acc": float(val_acc),
                "model_state": model.state_dict(),
            }, args.out)
            mark = " *BEST*"

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:4.1f}s) | "
            f"train loss={tr_loss/max(1,tr_tot):.4f} acc={100*tr_ok/max(1,tr_tot):5.2f}% | "
            f"val loss={val_loss:.4f} acc={100*val_acc:5.2f}%{mark}",
            flush=True,
        )

    print(f"\n=== Training completato in {time.time() - t_start:.1f}s | Best Val Acc: {best_acc * 100:.2f}% ===")
    print(f"Modello salvato in: {args.out}\n")

    print("Accuratezza per classe (validation):")
    for i, cname in enumerate(CLASSES):
        row_sum = sum(best_conf[i])
        if row_sum == 0:
            continue
        rec = 100.0 * best_conf[i][i] / row_sum
        print(f"  {PIECE_SHORT[cname]} ({cname:13s}): {best_conf[i][i]:3d}/{row_sum:3d} ({rec:5.1f}%)")

    if best_errors:
        print(f"\nErrori su validation ({len(best_errors)} totali, primi 15):")
        for path, t, p in best_errors[:15]:
            rel = os.path.relpath(path, args.dataset)
            print(f"  {rel}: vero={CLASSES[t]} -> predetto={CLASSES[p]}")


if __name__ == "__main__":
    main()
