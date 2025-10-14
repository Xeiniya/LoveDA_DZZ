"""Веса тайлов для более частого показа редкого класса (oversampling)."""
import numpy as np

from dataset import read_mask
from utils import CLASS_NAMES, IGNORE_INDEX


def class_fraction_per_tile(ds, class_name="agriculture"):
    """Доля пикселей класса в каждом тайле датасета LoveDATiles (режим grid)."""
    cls = CLASS_NAMES.index(class_name)
    frac = np.zeros(len(ds.index))
    cur_i, mask = None, None
    for k, (i, y, x) in enumerate(ds.index):
        if i != cur_i:
            cur_i, mask = i, read_mask(ds.pairs[i][1])
        m = mask[y:y + ds.tile, x:x + ds.tile]
        valid = m != IGNORE_INDEX
        frac[k] = (m[valid] == cls).mean() if valid.any() else 0.0
    return frac


def tile_weights(frac, alpha):
    """w = 1 + alpha * доля класса в тайле."""
    return 1.0 + alpha * frac


def effective_share(frac, alpha):
    """Ожидаемая доля пикселей класса в обучающих батчах при выбранном alpha."""
    w = tile_weights(frac, alpha)
    return float((w * frac).sum() / w.sum())
