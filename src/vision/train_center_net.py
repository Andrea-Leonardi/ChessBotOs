"""Physics-augmented trainer for the DSNT (Soft-Argmax) Z=0 piece base center network.

Key design choices:
  1. Exact Physics-Preserving Augmentation:
     Random horizontal/vertical flips, 360-degree rotations, scaling, and +/-14 px translations
     transform the RGB image, the ground-truth base center (cx, cy), AND the 2D camera-nadir
     parallax vector (vx, vy) by the EXACT same affine matrix! This turns ~250-350 hand clicks
     into 10,000+ physically consistent training examples across all angles and offsets.
  2. DSNT Hybrid Loss (Nibali et al., 2018):
     Combines sub-pixel Smooth-L1 coordinate loss with Jensen-Shannon divergence regularization
     against a target 2D Gaussian heatmap (sigma = 1.5 heatmap px) to keep heatmaps sharp & unimodal.
  3. Zero-Leakage Capture-Level Split + In-RAM Caching:
     Holds out entire captures for validation and pre-caches all crops in RAM (~40s on RTX 4070).
  4. Physical Millimeter Metrics:
     Tracks mean, median, and 95th-percentile localization error in real millimeters (mm).

Usage (from ChessBotOs root):
    python -m src.vision.train_center_net
    python -m src.vision.train_center_net --epochs 80 --arch resnet34
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.vision.center_net import (
    CENTER_IMG_SIZE,
    CROP_SIDE_PX,
    DEFAULT_CENTER_MODEL_PATH,
    BaseCenterDSNTNet,
    build_input_tensor,
    crop_px_to_norm,
    dsnt_js_divergence_loss,
    make_target_gaussian_heatmap,
    norm_to_crop_px,
)
from src.vision.piece_classifier import PIECE_SHORT
from src.vision.piece_locator import MM_PER_PX

DEFAULT_DATASET_DIR = os.path.join(_ROOT_DIR, "datasets", "v2_esp32s3")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_center_samples(dataset_dir: str) -> list[dict]:
    csv_path = os.path.join(dataset_dir, "centers.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"centers.csv not found: {csv_path}\n"
            f"Label ~200-350 piece base centers first with: python -m src.vision.label_centers"
        )
    samples: list[dict] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            full_p = os.path.join(dataset_dir, row["rel_path"].strip())
            if not os.path.exists(full_p):
                continue
            samples.append({
                "path": full_p,
                "rel_path": row["rel_path"].strip(),
                "capture_id": row["capture_id"].strip(),
                "square": row["square"].strip(),
                "label": row["label"].strip(),
                "cx_px": float(row["cx_px"]),
                "cy_px": float(row["cy_px"]),
                "nadir_vx": float(row["nadir_vx"]),
                "nadir_vy": float(row["nadir_vy"]),
            })
    return samples


def split_samples_by_capture(samples: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Stratified capture-level split so train & val never share the exact same board photo."""
    rng = random.Random(seed)
    by_cap: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        by_cap[s["capture_id"]].append(s)

    caps_by_lbl: dict[str, list[str]] = defaultdict(list)
    for cid, items in sorted(by_cap.items()):
        dom = Counter(x["label"] for x in items).most_common(1)[0][0]
        caps_by_lbl[dom].append(cid)

    val_caps: set[str] = set()
    for _, cids in sorted(caps_by_lbl.items()):
        rng.shuffle(cids)
        if len(cids) >= 2:
            n_val = max(1, int(round(len(cids) * val_ratio)))
            val_caps.update(cids[:n_val])

    train_s = [s for s in samples if s["capture_id"] not in val_caps]
    val_s = [s for s in samples if s["capture_id"] in val_caps]
    if not val_s:
        shuffled = list(samples)
        rng.shuffle(shuffled)
        n_v = max(1, int(round(len(shuffled) * val_ratio)))
        return shuffled[n_v:], shuffled[:n_v]
    return train_s, val_s


def augment_center_sample(
    img_bgr: np.ndarray,
    cx: float,
    cy: float,
    vx: float,
    vy: float,
) -> tuple[np.ndarray, float, float, float, float]:
    """Apply exact physics-preserving geometric + photometric augmentation to (image, keypoint, nadir_vec)."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    # 1. Random horizontal & vertical flips (mirror both keypoint and parallax direction!)
    if random.random() < 0.5:
        out = cv2.flip(out, 1)
        cx = w - cx
        vx = -vx
    if random.random() < 0.5:
        out = cv2.flip(out, 0)
        cy = h - cy
        vy = -vy

    # 2. Random 360 deg rotation + slight scale + translation (keep keypoint safely inside crop)
    angle_deg = random.uniform(-180.0, 180.0)
    scale = random.uniform(0.92, 1.08)
    tx = random.uniform(-14.0, 14.0)
    ty = random.uniform(-14.0, 14.0)

    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    ncx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
    ncy = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]

    # If translation pushed the base too close to the edge, drop translation while keeping rotation
    margin = 18.0
    if not (margin <= ncx <= w - margin and margin <= ncy <= h - margin):
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
        scale = 1.0
        ncx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
        ncy = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]

    out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    cx, cy = float(ncx), float(ncy)

    # Rotate the 2D parallax lean vector by the exact same pure rotation matrix (M[:2, :2] / scale)
    R = M[:2, :2] / max(scale, 1e-6)
    nvx = float(R[0, 0] * vx + R[0, 1] * vy)
    nvy = float(R[1, 0] * vx + R[1, 1] * vy)

    # 3. Photometric augmentation: brightness/contrast, saturation/hue jitter, occasional mild blur
    alpha = random.uniform(0.75, 1.25)
    beta = random.uniform(-22.0, 22.0)
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if random.random() < 0.65:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-5.0, 5.0)) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.80, 1.22), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if random.random() < 0.20:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=random.uniform(0.3, 1.0))

    return out, cx, cy, nvx, nvy


class BaseCenterDataset(Dataset):
    """In-RAM cached dataset of piece crops with exact Z=0 base center targets."""

    def __init__(self, samples: list[dict], img_size: int = CENTER_IMG_SIZE, augment: bool = False):
        self.samples = samples
        self.img_size = img_size
        self.augment = augment
        self.images: list[np.ndarray] = []
        for s in samples:
            im = cv2.imread(s["path"])
            if im is None:
                raise RuntimeError(f"Failed to read image: {s['path']}")
            self.images.append(im)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        s = self.samples[idx]
        img = self.images[idx]
        cx, cy = s["cx_px"], s["cy_px"]
        vx, vy = s["nadir_vx"], s["nadir_vy"]

        if self.augment:
            img, cx, cy, vx, vy = augment_center_sample(img, cx, cy, vx, vy)

        crop_side = img.shape[0]
        x_tensor = build_input_tensor(img, (vx, vy), img_size=self.img_size)
        nx, ny = crop_px_to_norm(cx, cy, crop_side=crop_side)
        target = torch.tensor([nx, ny], dtype=torch.float32)
        return x_tensor, target, s["label"]


def safe_torch_save(obj: dict, path: str, retries: int = 8, delay: float = 0.5) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    for attempt in range(1, retries + 1):
        try:
            torch.save(obj, tmp)
            os.replace(tmp, path)
            return
        except (PermissionError, RuntimeError, OSError) as exc:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            if attempt == retries:
                raise RuntimeError(f"Unable to save {path}: {exc}") from exc
            time.sleep(delay)


def evaluate(
    model: BaseCenterDSNTNet,
    loader: DataLoader,
    device: torch.device,
    crop_side: int = CROP_SIDE_PX,
) -> tuple[float, float, float, dict[str, list[float]]]:
    """Compute validation localization error in physical millimeters (mean, median, p95, per-class)."""
    model.eval()
    errs_mm: list[float] = []
    per_cls: dict[str, list[float]] = defaultdict(list)

    with torch.no_grad():
        for x, gt_norm, labels in loader:
            x = x.to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    pred_norm, _ = model(x)
            else:
                pred_norm, _ = model(x)
            p_np = pred_norm.float().cpu().numpy()
            g_np = gt_norm.numpy()

            for i in range(len(labels)):
                px, py = norm_to_crop_px(float(p_np[i, 0]), float(p_np[i, 1]), crop_side=crop_side)
                gx, gy = norm_to_crop_px(float(g_np[i, 0]), float(g_np[i, 1]), crop_side=crop_side)
                err = float(math.hypot(px - gx, py - gy) * MM_PER_PX)
                errs_mm.append(err)
                per_cls[labels[i]].append(err)

    arr = np.array(errs_mm, dtype=np.float64)
    return float(arr.mean()), float(np.median(arr)), float(np.percentile(arr, 95)), per_cls


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ChessBot DSNT Z=0 Piece Base Center Regressor")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_DIR, help="Dataset dir containing centers.csv")
    parser.add_argument("--arch", default="resnet34", choices=["resnet34", "resnet18"])
    parser.add_argument("--epochs", type=int, default=80, help="Training epochs (default: 80)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--out", default=DEFAULT_CENTER_MODEL_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== ChessBot DSNT Base-Center Trainer ({args.arch}) ===", flush=True)
    print(f"Device: {device} ({dev_name}) | img_size={CENTER_IMG_SIZE} | epochs={args.epochs}", flush=True)

    samples = load_center_samples(args.dataset)
    if len(samples) < 20:
        raise RuntimeError(f"Too few labeled centers ({len(samples)}). Label at least ~100-250 pieces with label_centers.py.")

    train_s, val_s = split_samples_by_capture(samples, args.val_ratio, args.seed)
    print(f"Samples: {len(samples)} total -> {len(train_s)} train | {len(val_s)} val", flush=True)

    train_ds = BaseCenterDataset(train_s, img_size=CENTER_IMG_SIZE, augment=True)
    val_ds = BaseCenterDataset(val_s, img_size=CENTER_IMG_SIZE, augment=False)
    crop_side = train_ds.images[0].shape[0]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = BaseCenterDSNTNet(backbone_name=args.arch, pretrained=True, img_size=CENTER_IMG_SIZE).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    hm_side = CENTER_IMG_SIZE // 4
    best_mm = float("inf")
    best_per_cls: dict[str, list[float]] = {}
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n_seen = 0
        t_ep = time.time()

        for x, gt_norm, _ in train_loader:
            bs = x.size(0)
            x = x.to(device, non_blocking=True)
            gt_norm = gt_norm.to(device, non_blocking=True)
            target_hm = make_target_gaussian_heatmap(gt_norm, hm_side, hm_side, sigma_px=1.5)

            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    pred_norm, pred_probs = model(x)
                    loss_coord = F.smooth_l1_loss(pred_norm, gt_norm, beta=0.05)
                    loss_js = dsnt_js_divergence_loss(pred_probs.float(), target_hm.float())
                    loss = loss_coord + 0.15 * loss_js
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                pred_norm, pred_probs = model(x)
                loss_coord = F.smooth_l1_loss(pred_norm, gt_norm, beta=0.05)
                loss_js = dsnt_js_divergence_loss(pred_probs, target_hm)
                loss = loss_coord + 0.15 * loss_js
                loss.backward()
                optimizer.step()

            tr_loss += float(loss.item()) * bs
            n_seen += bs

        scheduler.step()
        val_mean, val_med, val_p95, per_cls = evaluate(model, val_loader, device, crop_side=crop_side)
        mark = ""
        if val_mean < best_mm:
            best_mm = val_mean
            best_per_cls = per_cls
            safe_torch_save({
                "arch": args.arch,
                "img_size": CENTER_IMG_SIZE,
                "crop_side_px": crop_side,
                "val_mean_mm": float(val_mean),
                "val_median_mm": float(val_med),
                "val_p95_mm": float(val_p95),
                "model_state": model.state_dict(),
            }, args.out)
            mark = " *BEST*"

        if epoch == 1 or epoch % 5 == 0 or mark:
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({time.time()-t_ep:3.1f}s) | "
                f"loss={tr_loss/max(1,n_seen):.4f} | "
                f"val mean={val_mean:.2f}mm med={val_med:.2f}mm p95={val_p95:.2f}mm{mark}",
                flush=True,
            )

    print(f"\n=== Training done in {time.time()-t0:.1f}s | Best Val Mean Error: {best_mm:.2f} mm ===", flush=True)
    print(f"Saved model to: {args.out}\n", flush=True)
    print("Per-class validation localization error (mm):")
    for lbl in sorted(best_per_cls.keys()):
        arr = np.array(best_per_cls[lbl], dtype=np.float64)
        print(f"  {PIECE_SHORT.get(lbl, lbl)} ({lbl:13s}, n={len(arr):2d}): mean={arr.mean():.2f} mm | max={arr.max():.2f} mm")


if __name__ == "__main__":
    main()
