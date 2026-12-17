"""Physics-informed DSNT (Soft-Argmax) neural network for sub-pixel Z=0 chess piece base localization.

Reference:
  Nibali et al., "Numerical Coordinate Regression with Convolutional Neural Networks" (DSNT, 2018).

Why this works far better than classical thresholding or direct FC (x, y) regression:
  1. 5-Channel Physics Input (RGB + CoordConv Parallax Vector):
     Besides the 136x136 RGB crop (resized to 160x160), two constant spatial channels pass the
     normalized radial vector `(center_px - cam_nadir_px) / 400.0`. This tells the network BOTH
     the direction and magnitude of 3D perspective lean for that square, so it knows where the
     physical Z=0 wooden base sits underneath the leaning crown.
  2. U-Net / FPN Skip-Connection Decoder (40x40 Heatmap):
     Skip connections from ResNet-34 stages 1..4 preserve sharp fine-scale base-rim edges at
     stride-4 resolution (40x40 heatmap for a 160x160 input).
  3. Differentiable Soft-Argmax (DSNT):
     Normalizes the 40x40 heatmap into a 2D probability distribution via spatial softmax and
     computes the continuous sub-pixel expectation (x, y) via inner product with coordinate grids.
     Eliminates heatmap quantization error while keeping full spatial inductive bias.
"""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

VISION_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(VISION_DIR, "models")
DEFAULT_CENTER_MODEL_PATH = os.path.join(MODELS_DIR, "best_base_center_dsnt.pth")

CENTER_IMG_SIZE = 160   # Input resolution (multiple of 32 -> 40x40 stride-4 heatmap)
CROP_SIDE_PX = 136      # 100 px square + 2 * 18 px (5.7 mm) real margin
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class SoftArgmax2D(nn.Module):
    """Differentiable Spatial-to-Numerical Transform (DSNT) layer.

    Maps raw heatmap logits of shape (B, 1, H, W) to:
      - coords: (B, 2) continuous normalized coordinates (x, y) in [-1, +1]
      - probs:  (B, 1, H, W) normalized spatial probability distribution (sums to 1)
    """

    def __init__(self, height: int, width: int):
        super().__init__()
        # Cell-center coordinate grids in [-1, +1] so pixel centers align symmetrically
        xs = torch.linspace(-1.0 + 1.0 / width, 1.0 - 1.0 / width, width)
        ys = torch.linspace(-1.0 + 1.0 / height, 1.0 - 1.0 / height, height)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        # meshgrid returns 0-stride expanded views -> .contiguous().clone() gives owned memory for load_state_dict()
        self.register_buffer("grid_x", xx.reshape(1, 1, height, width).contiguous().clone())
        self.register_buffer("grid_y", yy.reshape(1, 1, height, width).contiguous().clone())

    def forward(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = logits.shape
        probs = F.softmax(logits.reshape(b, c, h * w), dim=-1).view(b, c, h, w)
        exp_x = torch.sum(probs * self.grid_x, dim=(-2, -1))  # (B, 1)
        exp_y = torch.sum(probs * self.grid_y, dim=(-2, -1))  # (B, 1)
        coords = torch.cat([exp_x, exp_y], dim=-1)            # (B, 2) -> (x, y) in [-1, +1]
        return coords, probs


class _UpBlock(nn.Module):
    """Bilinear 2x upsample + skip concatenation + 2x Conv-BN-ReLU refinement."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class BaseCenterDSNTNet(nn.Module):
    """ResNet-34 encoder (5-channel RGB + nadir vector) + U-Net decoder + DSNT SoftArgmax2D head."""

    def __init__(self, backbone_name: str = "resnet34", pretrained: bool = True, img_size: int = CENTER_IMG_SIZE):
        super().__init__()
        self.backbone_name = backbone_name
        self.img_size = img_size

        if backbone_name == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            enc = models.resnet34(weights=weights)
            c1, c2, c3, c4 = 64, 128, 256, 512
        elif backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            enc = models.resnet18(weights=weights)
            c1, c2, c3, c4 = 64, 128, 256, 512
        else:
            raise ValueError(f"Unsupported backbone '{backbone_name}'. Use 'resnet34' or 'resnet18'.")

        # Adapt conv1 from 3 channels (RGB) -> 5 channels (RGB + nadir_vx + nadir_vy)
        # Copy pretrained RGB kernels verbatim and zero-initialize the 2 extra CoordConv channels
        old_conv = enc.conv1
        new_conv = nn.Conv2d(
            5,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight[:, :3].copy_(old_conv.weight)
            new_conv.weight[:, 3:].zero_()
        self.stem = nn.Sequential(new_conv, enc.bn1, enc.relu, enc.maxpool)  # stride 4 -> 40x40
        self.layer1 = enc.layer1  # stride 4  -> 40x40, c1=64
        self.layer2 = enc.layer2  # stride 8  -> 20x20, c2=128
        self.layer3 = enc.layer3  # stride 16 -> 10x10, c3=256
        self.layer4 = enc.layer4  # stride 32 -> 5x5,   c4=512

        # Lightweight U-Net decoder restoring stride-4 (40x40) spatial precision
        self.up3 = _UpBlock(c4, c3, 192)
        self.up2 = _UpBlock(192, c2, 128)
        self.up1 = _UpBlock(128, c1, 64)
        self.head = nn.Conv2d(64, 1, kernel_size=1)

        hm_side = img_size // 4
        self.dsnt = SoftArgmax2D(hm_side, hm_side)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: (B, 5, H, W) tensor = normalized RGB (3 ch) + nadir parallax vector (2 ch).
        Returns:
            coords_norm: (B, 2) predicted Z=0 base center in [-1, +1] crop coordinates.
            prob_map:    (B, 1, H/4, W/4) spatial probability distribution (sums to 1).
        """
        s0 = self.stem(x)
        f1 = self.layer1(s0)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        d3 = self.up3(f4, f3)
        d2 = self.up2(d3, f2)
        d1 = self.up1(d2, f1)
        logits = self.head(d1)
        return self.dsnt(logits)


def make_target_gaussian_heatmap(
    coords_norm: torch.Tensor,
    height: int,
    width: int,
    sigma_px: float = 1.5,
) -> torch.Tensor:
    """Build normalized 2D Gaussian target heatmaps centered at ground-truth `coords_norm` in [-1, +1]."""
    device = coords_norm.device
    xs = torch.linspace(-1.0 + 1.0 / width, 1.0 - 1.0 / width, width, device=device)
    ys = torch.linspace(-1.0 + 1.0 / height, 1.0 - 1.0 / height, height, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    # Convert sigma from heatmap pixels to normalized [-1, +1] units (span = 2.0)
    sx = sigma_px * (2.0 / width)
    sy = sigma_px * (2.0 / height)

    gx = coords_norm[:, 0].view(-1, 1, 1, 1)
    gy = coords_norm[:, 1].view(-1, 1, 1, 1)
    g = torch.exp(-0.5 * (((xx.view(1, 1, height, width) - gx) / sx) ** 2 + ((yy.view(1, 1, height, width) - gy) / sy) ** 2))
    g = g / g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    return g


def dsnt_js_divergence_loss(pred_probs: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence between predicted heatmap and target Gaussian (DSNT regularization).

    Encourages the spatial softmax heatmap to stay sharp, unimodal, and centered on the ground truth,
    preventing diffuse multi-modal blobs that accidentally average to the right mean.
    """
    eps = 1e-8
    p = pred_probs.clamp_min(eps)
    q = target_probs.clamp_min(eps)
    m = 0.5 * (p + q)
    kl_pm = torch.sum(p * torch.log(p / m), dim=(-2, -1))
    kl_qm = torch.sum(q * torch.log(q / m), dim=(-2, -1))
    return 0.5 * (kl_pm + kl_qm).mean()


def crop_px_to_norm(cx_px: float, cy_px: float, crop_side: int = CROP_SIDE_PX) -> tuple[float, float]:
    """Convert pixel coordinates [0, crop_side] to DSNT normalized coordinates [-1, +1]."""
    nx = (2.0 * float(cx_px) / float(crop_side)) - 1.0
    ny = (2.0 * float(cy_px) / float(crop_side)) - 1.0
    return nx, ny


def norm_to_crop_px(nx: float, ny: float, crop_side: int = CROP_SIDE_PX) -> tuple[float, float]:
    """Convert DSNT normalized coordinates [-1, +1] back to pixel coordinates [0, crop_side]."""
    cx = 0.5 * (float(nx) + 1.0) * float(crop_side)
    cy = 0.5 * (float(ny) + 1.0) * float(crop_side)
    return cx, cy


def build_input_tensor(
    crop_bgr: np.ndarray,
    nadir_vec: tuple[float, float],
    img_size: int = CENTER_IMG_SIZE,
) -> torch.Tensor:
    """Convert one BGR crop + normalized camera-nadir vector (vx, vy) into a (5, H, W) float32 tensor."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != img_size or rgb.shape[1] != img_size:
        rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    rgb_f = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(rgb_f, (2, 0, 1))  # (3, H, W)

    vx = float(np.clip(nadir_vec[0], -1.5, 1.5))
    vy = float(np.clip(nadir_vec[1], -1.5, 1.5))
    coord = np.empty((2, img_size, img_size), dtype=np.float32)
    coord[0].fill(vx)
    coord[1].fill(vy)
    return torch.from_numpy(np.concatenate([chw, coord], axis=0))


class PieceCenterPredictor:
    """Lazy-loaded GPU batch predictor for sub-millimeter piece base centers."""

    def __init__(self, model_path: str | None = None):
        self.requested_path = model_path
        self.model: BaseCenterDSNTNet | None = None
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size: int = CENTER_IMG_SIZE
        self.crop_side_px: int = CROP_SIDE_PX
        self.loaded_path: str | None = None
        self._tried_load: bool = False

    def _resolve_path(self) -> str | None:
        if self.requested_path and os.path.exists(self.requested_path):
            return self.requested_path
        if os.path.exists(DEFAULT_CENTER_MODEL_PATH):
            return DEFAULT_CENTER_MODEL_PATH
        return None

    def is_available(self) -> bool:
        return self.load()

    def load(self) -> bool:
        if self.model is not None:
            return True
        if self._tried_load:
            return False
        self._tried_load = True

        path = self._resolve_path()
        if path is None:
            return False

        ckpt: dict[str, Any] = torch.load(path, map_location=self.device, weights_only=True)
        arch = str(ckpt.get("arch", "resnet34"))
        self.img_size = int(ckpt.get("img_size", CENTER_IMG_SIZE))
        self.crop_side_px = int(ckpt.get("crop_side_px", CROP_SIDE_PX))

        model = BaseCenterDSNTNet(backbone_name=arch, pretrained=False, img_size=self.img_size)
        model.load_state_dict(ckpt["model_state"])
        model.to(self.device)
        model.eval()

        self.model = model
        self.loaded_path = path
        val_mm = ckpt.get("val_mean_mm")
        mm_str = f" | val_err={val_mm:.2f} mm" if isinstance(val_mm, (int, float)) else ""
        print(f"[VISION] DSNT Base-Center model loaded: {arch} ({os.path.basename(path)}{mm_str}) on {self.device}")
        return True

    def predict_batch(
        self,
        crops_bgr: list[np.ndarray],
        nadir_vecs: list[tuple[float, float]],
    ) -> list[tuple[float, float, float]]:
        """Predict (cx_crop_px, cy_crop_px, sharpness_conf) for a batch of padded piece crops."""
        if not crops_bgr or not self.load() or self.model is None:
            return []

        tensors = [build_input_tensor(crop, nv, img_size=self.img_size) for crop, nv in zip(crops_bgr, nadir_vecs)]
        batch = torch.stack(tensors).to(self.device, non_blocking=True)

        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    coords_norm, prob_maps = self.model(batch)
            else:
                coords_norm, prob_maps = self.model(batch)
            coords_np = coords_norm.float().cpu().numpy()
            # Confidence metric: spatial peak concentration (max probability of the 40x40 heatmap)
            peaks = prob_maps.float().amax(dim=(-2, -1)).squeeze(1).cpu().numpy()

        results: list[tuple[float, float, float]] = []
        for i in range(len(crops_bgr)):
            cx, cy = norm_to_crop_px(float(coords_np[i, 0]), float(coords_np[i, 1]), crop_side=self.crop_side_px)
            # Peak of a 2D Gaussian with sigma=1.5 px is ~0.070 -> normalize to [0, 1] readability
            conf = float(np.clip(peaks[i] / 0.055, 0.0, 1.0))
            results.append((cx, cy, conf))
        return results


_DEFAULT_CENTER_PREDICTOR = PieceCenterPredictor()


def get_default_center_predictor() -> PieceCenterPredictor:
    return _DEFAULT_CENTER_PREDICTOR
