"""Общие константы и вспомогательные функции (без зависимости от PyTorch)."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np

NUM_CLASSES = 7
IGNORE_INDEX = 255
CLASS_NAMES = ["background", "building", "road", "water", "barren", "forest", "agriculture"]
CLASS_NAMES_RU = ["Фон", "Здания", "Дороги", "Вода", "Открытый грунт", "Лес", "С/х угодья"]
# Официальная палитра LoveDA (RGB)
PALETTE = np.array(
    [
        [255, 255, 255],
        [255, 0, 0],
        [255, 255, 0],
        [0, 0, 255],
        [159, 129, 183],
        [0, 255, 0],
        [255, 195, 128],
    ],
    dtype=np.uint8,
)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Фиксирует генераторы random, NumPy и PyTorch (если установлен)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def remap_mask(mask: np.ndarray) -> np.ndarray:
    """LoveDA: 1..7 -> 0..6, 0 (no-data) и любые прочие значения -> IGNORE_INDEX."""
    mask = mask.astype(np.int16)
    out = np.full(mask.shape, IGNORE_INDEX, dtype=np.uint8)
    valid = (mask >= 1) & (mask <= NUM_CLASSES)
    out[valid] = (mask[valid] - 1).astype(np.uint8)
    return out


def enet_class_weights(freq, c: float = 1.02, normalize: bool = True) -> np.ndarray:
    """Веса классов по схеме ENet: w_c = 1 / ln(c + f_c), нормированные к среднему 1."""
    freq = np.asarray(freq, dtype=np.float64)
    w = 1.0 / np.log(c + freq)
    if normalize:
        w = w / w.mean()
    return w


def colorize(mask: np.ndarray) -> np.ndarray:
    """Маска индексов 0..6 (255 = без разметки) -> RGB-изображение (без разметки = чёрный)."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    valid = mask != IGNORE_INDEX
    rgb[valid] = PALETTE[mask[valid]]
    return rgb


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
