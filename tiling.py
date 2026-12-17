"""Тайлинг и весовое окно для сборки предсказаний (формулы 3.2 и 3.4)."""
from __future__ import annotations

import math

import numpy as np


def tile_positions(length: int, tile: int, overlap: int = 0) -> list[int]:
    """Позиции окна по одной оси; последнее окно выравнивается по краю.

    n = ceil((L - t) / s) + 1, где s = t - o.
    """
    if tile >= length:
        return [0]
    stride = tile - overlap
    if stride <= 0:
        raise ValueError("overlap должен быть меньше tile")
    n = math.ceil((length - tile) / stride) + 1
    return sorted({min(i * stride, length - tile) for i in range(n)})


def tile_grid(height: int, width: int, tile: int, overlap: int = 0) -> list[tuple[int, int]]:
    return [(y, x) for y in tile_positions(height, tile, overlap) for x in tile_positions(width, tile, overlap)]


def weight_window(tile: int) -> np.ndarray:
    """Произведение треугольных профилей a_u = min(u, t-1-u) + 1, нормированное к максимуму 1."""
    u = np.arange(tile)
    a = np.minimum(u, tile - 1 - u) + 1
    return (np.outer(a, a) / a.max() ** 2).astype(np.float32)
