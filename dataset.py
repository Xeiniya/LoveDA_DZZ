"""Загрузка LoveDA, разбиение, тайлы, аугментации."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from tiling import tile_grid
from utils import IMAGENET_MEAN, IMAGENET_STD, remap_mask


def list_pairs(root: str | Path, split: str = "Train", domain: str = "Urban") -> list[tuple[str, str]]:
    """Пары (снимок, маска) из <root>/<split>/<domain>/images_png и masks_png."""
    base = Path(root) / split / domain
    img_dir, mask_dir = base / "images_png", base / "masks_png"
    pairs = []
    for img in sorted(img_dir.glob("*.png")):
        m = mask_dir / img.name
        if m.exists():
            pairs.append((str(img), str(m)))
    return pairs


def split_pairs(pairs, frac: float = 0.1, seed: int = 0):
    """Делит список пар на (основную, отложенную) части по снимкам.

    seed разбиения задаётся отдельно от seed обучения (--split-seed), чтобы разброс
    между повторами отражал только случайность обучения.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pairs))
    n_hold = max(1, int(round(len(pairs) * frac)))
    hold = sorted(idx[:n_hold])
    main = sorted(idx[n_hold:])
    return [pairs[i] for i in main], [pairs[i] for i in hold]


def read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        m = m[..., 0]
    return remap_mask(m)


def _affine(border):
    import albumentations as A

    kw = dict(scale=(0.85, 1.15), rotate=(-15, 15), p=0.5)
    try:  # albumentations >= 1.4.x
        return A.Affine(border_mode=border, **kw)
    except TypeError:  # старые версии
        return A.Affine(mode=border, **kw)


def get_transforms(mode: str = "basic"):
    """none — только нормализация; basic — отражения и повороты на 90°; strong — + аффинные, цвет, размытие."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    tail = [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0), ToTensorV2()]
    if mode == "none":
        return A.Compose(tail)
    basic = [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5)]
    if mode == "basic":
        return A.Compose(basic + tail)
    if mode == "strong":
        strong = [
            _affine(cv2.BORDER_REFLECT_101),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10, p=0.3),
            A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=5)], p=0.2),
        ]
        return A.Compose(basic + strong + tail)
    raise ValueError(f"неизвестный режим аугментации: {mode}")


class LoveDATiles(Dataset):
    """Окна t×t из снимков 1024×1024.

    mode="grid"   — фиксированная сетка окон (как в основной серии курсовой);
    mode="random" — случайные окна, `crops_per_image` штук на снимок за эпоху
                    (больше разнообразия при том же числе шагов).
    """

    def __init__(self, pairs, tile=512, overlap=0, transform=None, mode="grid", crops_per_image=4, image_size=1024):
        self.pairs = list(pairs)
        self.tile, self.transform, self.mode = tile, transform, mode
        self.crops_per_image = crops_per_image
        self.image_size = image_size
        if mode == "grid":
            grid = tile_grid(image_size, image_size, tile, overlap)
            self.index = [(i, y, x) for i in range(len(self.pairs)) for (y, x) in grid]
        elif mode != "random":
            raise ValueError(mode)

    def __len__(self):
        return len(self.index) if self.mode == "grid" else len(self.pairs) * self.crops_per_image

    def __getitem__(self, k):
        if self.mode == "grid":
            i, y, x = self.index[k]
        else:
            i = k // self.crops_per_image
            y = x = None
        img_path, mask_path = self.pairs[i]
        img, mask = read_image(img_path), read_mask(mask_path)
        h, w = mask.shape
        if y is None:
            y = random.randint(0, max(0, h - self.tile))
            x = random.randint(0, max(0, w - self.tile))
        img = img[y : y + self.tile, x : x + self.tile]
        mask = mask[y : y + self.tile, x : x + self.tile]
        if self.transform is not None:
            out = self.transform(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1).copy()).float() / 255.0
            mask = torch.from_numpy(mask)
        return img, mask.long()


def class_pixel_counts(pairs, num_classes: int = 7) -> np.ndarray:
    """Число размеченных пикселей каждого класса (N_c в формуле 3.1)."""
    counts = np.zeros(num_classes, dtype=np.int64)
    for _, m in pairs:
        mask = read_mask(m)
        counts += np.bincount(mask[mask < num_classes].ravel(), minlength=num_classes)[:num_classes]
    return counts
