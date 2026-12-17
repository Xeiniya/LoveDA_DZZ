"""Метрики по матрице ошибок, анализ ошибок у границ, бутстрэп (только NumPy/OpenCV)."""
from __future__ import annotations

import numpy as np

from utils import IGNORE_INDEX, NUM_CLASSES


def confusion_matrix(y_true, y_pred, num_classes: int = NUM_CLASSES, ignore_index: int = IGNORE_INDEX) -> np.ndarray:
    """M[a, b] — число пикселей с истинным классом a и предсказанным b; пиксели ignore_index не учитываются."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    valid = y_true != ignore_index
    idx = num_classes * y_true[valid].astype(np.int64) + y_pred[valid].astype(np.int64)
    return np.bincount(idx, minlength=num_classes**2).reshape(num_classes, num_classes)


def scores(cm: np.ndarray) -> dict:
    """IoU, F1, точность, полнота по классам; mIoU, mF1, OA. Отсутствующий класс даёт NaN и не входит в среднее."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (tp + fp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn)
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
    total = cm.sum()
    return {
        "iou": iou.tolist(),
        "f1": f1.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "miou": float(np.nanmean(iou)),
        "mf1": float(np.nanmean(f1)),
        "oa": float(tp.sum() / total) if total else float("nan"),
        "gt_share": (cm.sum(axis=1) / total).tolist() if total else None,
        "pred_share": (cm.sum(axis=0) / total).tolist() if total else None,
    }


def miou_from_cm(cm: np.ndarray) -> float:
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.nanmean(tp / denom))


# ---------- ошибки у границ объектов ----------

def boundary_band(mask: np.ndarray, width: int = 5, ignore_index: int = IGNORE_INDEX) -> np.ndarray:
    """Полоса шириной `width` пикселей с каждой стороны от смены метки в эталоне."""
    import cv2

    m = mask.astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    edge = cv2.dilate(m, k3) != cv2.erode(m, k3)  # 1 пиксель с каждой стороны от смены метки
    if width > 1:
        k = np.ones((2 * (width - 1) + 1,) * 2, np.uint8)
        edge = cv2.dilate(edge.astype(np.uint8), k).astype(bool)
    return edge & (mask != ignore_index)


def error_location_counts(y_true: np.ndarray, y_pred: np.ndarray, width: int = 5) -> np.ndarray:
    """[ошибки у границ, пиксели у границ, ошибки внутри, пиксели внутри] для одного снимка."""
    valid = y_true != IGNORE_INDEX
    band = boundary_band(y_true, width)
    inner = valid & ~band
    err = (y_true != y_pred) & valid
    return np.array([(err & band).sum(), band.sum(), (err & inner).sum(), inner.sum()], dtype=np.int64)


def error_location_stats(counts: np.ndarray) -> dict:
    eb, nb, ei, ni = [float(v) for v in counts]
    return {
        "err_rate_border": eb / nb if nb else float("nan"),
        "err_rate_interior": ei / ni if ni else float("nan"),
        "share_of_errors_at_border": eb / (eb + ei) if (eb + ei) else float("nan"),
        "border_pixel_share": nb / (nb + ni) if (nb + ni) else float("nan"),
    }


# ---------- бутстрэп по снимкам ----------

def bootstrap_miou(per_image_cm: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """95 % доверительный интервал mIoU при пересэмплировании тестовых снимков."""
    rng = np.random.default_rng(seed)
    n = len(per_image_cm)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = miou_from_cm(per_image_cm[idx].sum(0))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"miou": miou_from_cm(per_image_cm.sum(0)), "ci_low": float(lo), "ci_high": float(hi), "n_images": n}


def paired_bootstrap(cm_a: np.ndarray, cm_b: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Парное сравнение двух моделей на одних и тех же снимках: Δ = mIoU(A) − mIoU(B)."""
    if cm_a.shape != cm_b.shape:
        raise ValueError("матрицы должны быть получены на одних и тех же снимках")
    rng = np.random.default_rng(seed)
    n = len(cm_a)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = miou_from_cm(cm_a[idx].sum(0)) - miou_from_cm(cm_b[idx].sum(0))
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    delta = miou_from_cm(cm_a.sum(0)) - miou_from_cm(cm_b.sum(0))
    # двусторонний p: доля бутстрэп-разностей по другую сторону от нуля
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"delta": float(delta), "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(p, 1.0))}
