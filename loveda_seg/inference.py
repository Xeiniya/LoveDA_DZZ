"""Предсказание для полного снимка скользящим окном с весовым окном (формула 3.4) и опциональным TTA.

Пример:
    python inference.py --ckpt runs/combo_strong_s42/best.pt --input imgs/ --output preds/ --overlap 256 --tta
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from tiling import tile_grid, weight_window
from utils import IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES, colorize


def build_model(encoder: str = "resnet34", weights: str | None = None, classes: int = NUM_CLASSES):
    import segmentation_models_pytorch as smp

    return smp.Unet(encoder_name=encoder, encoder_weights=weights, classes=classes)


def load_model(ckpt_path: str, device: str = "cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["config"]["encoder"], weights=None)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["config"]


def normalize(img: np.ndarray) -> torch.Tensor:
    x = img.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1))


@torch.no_grad()
def _forward_tta(model, x: torch.Tensor, tta: bool) -> torch.Tensor:
    """Softmax-вероятности; при tta — среднее по исходному, H- и V-отражению."""
    p = model(x).softmax(1)
    if not tta:
        return p
    p = p + model(x.flip(-1)).softmax(1).flip(-1)
    p = p + model(x.flip(-2)).softmax(1).flip(-2)
    return p / 3.0


@torch.no_grad()
def predict_full(model, image: np.ndarray, tile: int = 512, overlap: int = 256, device: str = "cuda",
                 batch_size: int = 4, tta: bool = False, amp: bool = True) -> np.ndarray:
    """Возвращает вероятности классов (C, H, W) для RGB-снимка uint8 (H, W, 3)."""
    h, w = image.shape[:2]
    x_full = normalize(image)
    win = torch.from_numpy(weight_window(tile)).to(device)
    acc = torch.zeros((NUM_CLASSES, h, w), device=device)
    wsum = torch.zeros((h, w), device=device)
    coords = tile_grid(h, w, tile, overlap)
    use_amp = amp and str(device).startswith("cuda")
    for i in range(0, len(coords), batch_size):
        chunk = coords[i : i + batch_size]
        batch = torch.stack([x_full[:, y : y + tile, x : x + tile] for y, x in chunk]).to(device)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            probs = _forward_tta(model, batch, tta).float()
        for (y, x), p in zip(chunk, probs):
            acc[:, y : y + tile, x : x + tile] += p * win
            wsum[y : y + tile, x : x + tile] += win
    return (acc / wsum).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="PNG/JPG/TIF файл или папка")
    ap.add_argument("--output", required=True)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, _ = load_model(args.ckpt, args.device)
    src = Path(args.input)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in {".png", ".jpg", ".tif", ".tiff"})
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        img = cv2.cvtColor(cv2.imread(str(f), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        pred = predict_full(model, img, args.tile, args.overlap, args.device, tta=args.tta).argmax(0).astype(np.uint8)
        cv2.imwrite(str(out / f"{f.stem}_mask.png"), pred + 1)  # в кодировке LoveDA (1..7)
        cv2.imwrite(str(out / f"{f.stem}_color.png"), cv2.cvtColor(colorize(pred), cv2.COLOR_RGB2BGR))
        print("сохранено:", f.name)


if __name__ == "__main__":
    main()
