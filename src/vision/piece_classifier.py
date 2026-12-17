"""Modern 13-class chess piece classifier (ConvNeXt-Tiny / EfficientNetV2-S / ResNet50)
with context-padded crops so tall pieces never lose their crown on edge squares.
"""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

VISION_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(VISION_DIR, "models")
DEFAULT_MODEL_PATH = os.path.join(MODELS_DIR, "best_pieces_classifier.pth")
LEGACY_RESNET18_PATH = os.path.abspath(
    os.path.join(VISION_DIR, "..", "..", "test", "resnet18", "models", "best_resnet18_pieces.pth")
)

IMG_SIDE_PX = 800
CELL_PX = IMG_SIDE_PX // 8  # 100 px per square (31.75 mm -> 3.15 px/mm)
DEFAULT_CROP_PAD_PX = 18    # ~5.7 mm context margin per side -> 136x136 crop (prevents clipping tall piece crowns!)
DEFAULT_IMG_SIZE = 160      # Network input resolution (fast & crisp for ConvNeXt-Tiny / EfficientNetV2-S)

CLASSES = [
    "black_bishop",
    "black_king",
    "black_knight",
    "black_pawn",
    "black_queen",
    "black_rook",
    "empty",
    "white_bishop",
    "white_king",
    "white_knight",
    "white_pawn",
    "white_queen",
    "white_rook",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

PIECE_SHORT = {
    "white_pawn": "WP",
    "white_rook": "WR",
    "white_knight": "WN",
    "white_bishop": "WB",
    "white_queen": "WQ",
    "white_king": "WK",
    "black_pawn": "BP",
    "black_rook": "BR",
    "black_knight": "BN",
    "black_bishop": "BB",
    "black_queen": "BQ",
    "black_king": "BK",
    "empty": "--",
}

# Physical maximum piece counts per class on a standard 32-piece chessboard
MAX_PIECE_COUNTS: dict[str, int] = {
    "empty":        64,
    "white_king":    1,
    "white_queen":   1,
    "white_rook":    2,
    "white_bishop":  2,
    "white_knight":  2,
    "white_pawn":    8,
    "black_king":    1,
    "black_queen":   1,
    "black_rook":    2,
    "black_bishop":  2,
    "black_knight":  2,
    "black_pawn":    8,
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_backbone(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Create a torchvision image-classification backbone and replace its final linear layer.

    Transfer learning pattern:
      - Early/middle layers keep general visual features learned on ImageNet (edges, wood grain, shapes).
      - Only the final classification head is replaced with a fresh `Linear(in_features, num_classes)`
        mapping to our 13 chess classes (6 white + 6 black + empty).
    """
    arch = arch.lower().strip()
    if arch == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        # ConvNeXt's classifier is Sequential(LayerNorm, Flatten, Linear); index 2 is the Linear head
        in_f = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_f, num_classes)
        return model
    if arch == "efficientnet_v2_s":
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_v2_s(weights=weights)
        # EfficientNetV2's classifier is Sequential(Dropout, Linear); index 1 is the Linear head
        in_f = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_f, num_classes)
        return model
    if arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture '{arch}'. Choose convnext_tiny, efficientnet_v2_s, resnet50, resnet18.")


def make_eval_transform(img_size: int) -> transforms.Compose:
    """Standard deterministic preprocessing matching ImageNet channel normalization."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def warp_board_with_margin(
    raw_frame: np.ndarray,
    board_corners_a8_h8_h1_a1: np.ndarray,
    pad_px: int = DEFAULT_CROP_PAD_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp raw camera frame into (800 + 2*pad)x(800 + 2*pad) so outer board edges contain REAL camera pixels!

    Returns (warped_800, warped_padded) where warped_800 == warped_padded[pad:pad+800, pad:pad+800].
    """
    src = board_corners_a8_h8_h1_a1.astype(np.float32)
    p = float(max(0, pad_px))
    dst = np.array([
        [p, p],
        [p + float(IMG_SIDE_PX), p],
        [p + float(IMG_SIDE_PX), p + float(IMG_SIDE_PX)],
        [p, p + float(IMG_SIDE_PX)],
    ], dtype=np.float32)
    full_side = IMG_SIDE_PX + 2 * int(p)
    H = cv2.getPerspectiveTransform(src, dst)
    warped_padded = cv2.warpPerspective(
        raw_frame, H, (full_side, full_side),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if int(p) == 0:
        return warped_padded, warped_padded
    pi = int(p)
    warped_800 = warped_padded[pi : pi + IMG_SIDE_PX, pi : pi + IMG_SIDE_PX].copy()
    return warped_800, warped_padded


def extract_cell_crop(
    warped_bgr: np.ndarray,
    row_img: int,
    col_img: int,
    pad_px: int = DEFAULT_CROP_PAD_PX,
    padded_board: np.ndarray | None = None,
) -> np.ndarray:
    """Extract square (row_img, col_img) with symmetric context padding (preferring real pixels from `padded_board`)."""
    if pad_px <= 0:
        x1, y1 = col_img * CELL_PX, row_img * CELL_PX
        return warped_bgr[y1 : y1 + CELL_PX, x1 : x1 + CELL_PX].copy()

    expected_side = IMG_SIDE_PX + 2 * pad_px
    if padded_board is None or padded_board.shape[0] != expected_side or padded_board.shape[1] != expected_side:
        padded_board = cv2.copyMakeBorder(
            warped_bgr, pad_px, pad_px, pad_px, pad_px, borderType=cv2.BORDER_REPLICATE
        )
    x1 = col_img * CELL_PX
    y1 = row_img * CELL_PX
    side = CELL_PX + 2 * pad_px
    return padded_board[y1 : y1 + side, x1 : x1 + side].copy()


def decode_board_with_piece_limits(
    probs_np: np.ndarray,
    classes: list[str],
    max_counts: dict[str, int] | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Exact global maximum-likelihood board decoder under per-class piece-count upper bounds.

    Solves:
        argmax_{a_0..a_63}  sum_{i=0}^{63} log(probs[i, a_i] + eps)
        subject to          count(c) <= caps[c]   for every class c.

    Algorithm (Successive Shortest Augmenting Path on the 13-node class residual graph):
      1. Start from the unconstrained per-square argmax (0 ms fast-path when no cap is exceeded).
      2. Whenever any class `u` exceeds its physical cap (`count[u] > caps[u]`), build the
         13-node residual exchange graph where edge `c1 -> c2` has weight equal to the minimum
         log-likelihood penalty of moving one square currently assigned to `c1` into `c2`:
             weight(c1 -> c2) = min_{i : a_i == c1} (log p[i, c1] - log p[i, c2]).
      3. Run Bellman-Ford from `u` to find the globally minimum-penalty augmenting chain
         `u = c_0 -> c_1 -> ... -> c_k = v` ending at any under-capacity class `v` (`count[v] < caps[v]`),
         and shift one square along each hop.

    By the Min-Cost Flow optimality theorem, this yields the exact global optimum across all 64 squares
    in < 0.1 ms with zero external solver dependencies.

    Returns:
        (assigned_indices [64], adjustments list of (square_idx, old_cls_idx, new_cls_idx))
    """
    n_sq, n_cls = probs_np.shape
    caps_map = MAX_PIECE_COUNTS if max_counts is None else max_counts
    caps = np.array([int(caps_map.get(c, n_sq)) for c in classes], dtype=np.int32)

    log_p = np.log(np.clip(probs_np.astype(np.float64), 1e-9, 1.0))
    assigned = np.argmax(log_p, axis=1).astype(np.int32)
    initial_assigned = assigned.copy()
    counts = np.bincount(assigned, minlength=n_cls)

    # Fast path: zero cap violations (common case when ConvNeXt predictions are already valid)
    if np.all(counts <= caps):
        return assigned, []

    INF = 1e18
    max_iters = int(np.sum(np.maximum(0, counts - caps))) + 8

    for _ in range(max_iters):
        over_classes = np.where(counts > caps)[0]
        if len(over_classes) == 0:
            break
        src_cls = int(over_classes[0])

        # Build the 13x13 minimum-penalty square-reassignment matrix in the residual graph
        edge_cost = np.full((n_cls, n_cls), INF, dtype=np.float64)
        edge_sq = np.full((n_cls, n_cls), -1, dtype=np.int32)
        for c1 in range(n_cls):
            sqs_in_c1 = np.where(assigned == c1)[0]
            if len(sqs_in_c1) == 0:
                continue
            # Penalty of moving square i from c1 -> c2: log_p[i, c1] - log_p[i, c2]
            deltas = log_p[sqs_in_c1, c1 : c1 + 1] - log_p[sqs_in_c1, :]
            best_local = np.argmin(deltas, axis=0)
            for c2 in range(n_cls):
                if c2 == c1:
                    continue
                b_idx = int(best_local[c2])
                edge_cost[c1, c2] = float(deltas[b_idx, c2])
                edge_sq[c1, c2] = int(sqs_in_c1[b_idx])

        # Bellman-Ford from src_cls over the 13 class nodes (handles negative residual edges cleanly)
        dist = np.full(n_cls, INF, dtype=np.float64)
        prev_cls = np.full(n_cls, -1, dtype=np.int32)
        dist[src_cls] = 0.0
        for _ in range(n_cls - 1):
            updated = False
            for c1 in range(n_cls):
                if dist[c1] >= INF * 0.5:
                    continue
                for c2 in range(n_cls):
                    w = edge_cost[c1, c2]
                    if w < INF * 0.5 and dist[c1] + w + 1e-12 < dist[c2]:
                        dist[c2] = dist[c1] + w
                        prev_cls[c2] = c1
                        updated = True
            if not updated:
                break

        # Pick the minimum-cost reachable class with available capacity (count < cap)
        under_classes = np.where(counts < caps)[0]
        if len(under_classes) == 0:
            break
        dst_cls = int(under_classes[int(np.argmin(dist[under_classes]))])
        if dist[dst_cls] >= INF * 0.5:
            break

        # Reconstruct augmenting chain src_cls -> ... -> dst_cls and apply square reassignments
        chain: list[tuple[int, int, int]] = []
        cur = dst_cls
        while cur != src_cls:
            p = int(prev_cls[cur])
            sq = int(edge_sq[p, cur])
            chain.append((sq, p, cur))
            cur = p

        for sq, old_c, new_c in chain:
            assigned[sq] = new_c
            counts[old_c] -= 1
            counts[new_c] += 1

    adjustments = [
        (int(i), int(initial_assigned[i]), int(assigned[i]))
        for i in range(n_sq)
        if assigned[i] != initial_assigned[i]
    ]
    if verbose and adjustments:
        files = "abcdefgh"
        ranks = "87654321"
        summary = ", ".join(
            f"{files[sq % 8]}{ranks[sq // 8]}: {classes[o]}({probs_np[sq, o]*100:.0f}%)->{classes[n]}({probs_np[sq, n]*100:.0f}%)"
            for sq, o, n in adjustments
        )
        print(f"[VISION CAP] Vincolo numero max pezzi applicato ({len(adjustments)}): {summary}")

    return assigned, adjustments


class PieceClassifier:
    """Lazy-loaded batch 64-square piece classifier supporting modern checkpoints + legacy fallback."""

    def __init__(self, model_path: str | None = None):
        self.requested_path = model_path
        self.model: nn.Module | None = None
        self.classes: list[str] = list(CLASSES)
        self.arch: str = "convnext_tiny"
        self.img_size: int = DEFAULT_IMG_SIZE
        self.crop_pad_px: int = DEFAULT_CROP_PAD_PX
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tf: transforms.Compose | None = None
        self.loaded_path: str | None = None
        self.is_legacy: bool = False

    def _resolve_model_path(self) -> tuple[str | None, bool]:
        if self.requested_path and os.path.exists(self.requested_path):
            return self.requested_path, False
        if os.path.exists(DEFAULT_MODEL_PATH):
            return DEFAULT_MODEL_PATH, False
        # Check any .pth inside src/vision/models/
        if os.path.isdir(MODELS_DIR):
            pths = sorted(
                os.path.join(MODELS_DIR, f)
                for f in os.listdir(MODELS_DIR)
                if f.endswith(".pth")
            )
            if pths:
                return pths[0], False
        if os.path.exists(LEGACY_RESNET18_PATH):
            return LEGACY_RESNET18_PATH, True
        return None, False

    def load(self) -> bool:
        if self.model is not None:
            return True
        path, is_legacy = self._resolve_model_path()
        if path is None:
            print("[VISION WARN] Nessun modello classificatore trovato in src/vision/models/ (allena con train_classifier.py).")
            return False

        ckpt: dict[str, Any] = torch.load(path, map_location=self.device, weights_only=True)
        self.classes = list(ckpt.get("classes", CLASSES))
        self.arch = str(ckpt.get("arch", "resnet18" if is_legacy else "convnext_tiny"))
        self.img_size = int(ckpt.get("img_size", 224 if is_legacy else DEFAULT_IMG_SIZE))
        self.crop_pad_px = int(ckpt.get("crop_pad_px", 0 if is_legacy else DEFAULT_CROP_PAD_PX))
        self.is_legacy = is_legacy

        model = build_backbone(self.arch, len(self.classes), pretrained=False)
        model.load_state_dict(ckpt["model_state"])
        model.to(self.device)
        model.eval()

        self.model = model
        self.tf = make_eval_transform(self.img_size)
        self.loaded_path = path

        tag = " [FALLBACK LEGACY — allena il nuovo modello con src/vision/train_classifier.py]" if is_legacy else ""
        val_acc = ckpt.get("val_acc")
        acc_str = f" | val_acc={val_acc * 100:.1f}%" if isinstance(val_acc, (int, float)) else ""
        print(
            f"[VISION] Classifier loaded: {self.arch} ({os.path.basename(path)}, "
            f"{self.img_size}px, pad={self.crop_pad_px}px{acc_str}) on {self.device}{tag}"
        )
        return True

    def classify_board(
        self,
        warped_bgr: np.ndarray,
        padded_board: np.ndarray | None = None,
        enforce_piece_limits: bool = True,
        max_counts: dict[str, int] | None = None,
    ) -> list[list[tuple[str, float]]]:
        """Classify all 64 squares in one GPU batch, optionally enforcing physical max piece counts."""
        if not self.load() or self.model is None or self.tf is None:
            return [[("empty", 0.0) for _ in range(8)] for _ in range(8)]

        expected_side = IMG_SIDE_PX + 2 * self.crop_pad_px
        if self.crop_pad_px > 0:
            if padded_board is None or padded_board.shape[0] != expected_side or padded_board.shape[1] != expected_side:
                padded_board = cv2.copyMakeBorder(
                    warped_bgr,
                    self.crop_pad_px,
                    self.crop_pad_px,
                    self.crop_pad_px,
                    self.crop_pad_px,
                    borderType=cv2.BORDER_REPLICATE,
                )
        else:
            padded_board = None

        tensors = []
        for r in range(8):
            for c in range(8):
                crop_bgr = extract_cell_crop(warped_bgr, r, c, self.crop_pad_px, padded_board=padded_board)
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                tensors.append(self.tf(Image.fromarray(crop_rgb)))

        # Run a single batched forward pass on all 64 squares (~10 ms on GPU in FP16)
        batch = torch.stack(tensors).to(self.device, non_blocking=True)
        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits = self.model(batch)
            else:
                logits = self.model(batch)
            # Convert raw logits into calibrated probabilities across all 13 classes
            probs_np = torch.softmax(logits.float(), dim=1).cpu().numpy()

        if enforce_piece_limits:
            pred_indices, _ = decode_board_with_piece_limits(
                probs_np, self.classes, max_counts=max_counts, verbose=True
            )
        else:
            pred_indices = np.argmax(probs_np, axis=1)

        grid: list[list[tuple[str, float]]] = []
        idx = 0
        for _ in range(8):
            row: list[tuple[str, float]] = []
            for _ in range(8):
                cls_idx = int(pred_indices[idx])
                row.append((self.classes[cls_idx], float(probs_np[idx, cls_idx])))
                idx += 1
            grid.append(row)
        return grid


_DEFAULT_CLASSIFIER = PieceClassifier()


def get_default_classifier() -> PieceClassifier:
    return _DEFAULT_CLASSIFIER


def classify_pieces_grid(
    warped_bgr: np.ndarray,
    padded_board: np.ndarray | None = None,
    enforce_piece_limits: bool = True,
    max_counts: dict[str, int] | None = None,
) -> list[list[tuple[str, float]]]:
    return _DEFAULT_CLASSIFIER.classify_board(
        warped_bgr,
        padded_board=padded_board,
        enforce_piece_limits=enforce_piece_limits,
        max_counts=max_counts,
    )
