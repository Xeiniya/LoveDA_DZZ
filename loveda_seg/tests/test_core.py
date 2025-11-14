"""Проверки частей без GPU и без PyTorch:  python -m pytest -q tests  (или python tests/test_core.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics import (bootstrap_miou, boundary_band, confusion_matrix, error_location_counts,  # noqa: E402
                     error_location_stats, miou_from_cm, paired_bootstrap, scores)
from tiling import tile_grid, tile_positions, weight_window  # noqa: E402
from utils import IGNORE_INDEX, enet_class_weights, remap_mask  # noqa: E402


def test_tile_positions():
    assert tile_positions(1024, 512, 0) == [0, 512]          # основная серия: 4 окна
    assert tile_positions(1024, 512, 256) == [0, 256, 512]   # оценка с перекрытием: 9 окон
    assert tile_positions(1000, 512, 0) == [0, 488]          # последнее окно прижато к краю
    assert len(tile_grid(1024, 1024, 512, 256)) == 9


def test_weight_window():
    w = weight_window(512)
    assert w.shape == (512, 512) and np.isclose(w.max(), 1.0)
    assert w[0, 0] > 0 and np.allclose(w, w.T)


def test_remap():
    m = np.array([[0, 1, 7], [8, 4, 2]], np.uint8)
    assert remap_mask(m).tolist() == [[IGNORE_INDEX, 0, 6], [IGNORE_INDEX, 3, 1]]


def test_enet_weights_reproduce_table_3_1():
    f = np.array([48.45, 21.20, 9.28, 3.73, 7.57, 7.92, 1.86]) / 100
    w = enet_class_weights(f)
    assert np.allclose(np.round(w, 2), [0.21, 0.41, 0.79, 1.52, 0.93, 0.90, 2.24])
    assert np.isclose(w.mean(), 1.0)


def test_confusion_and_scores():
    gt = np.array([0, 0, 1, 1, 2, IGNORE_INDEX])
    pr = np.array([0, 1, 1, 1, 0, 2])
    cm = confusion_matrix(gt, pr, num_classes=3)
    assert cm.sum() == 5 and cm[0, 0] == 1 and cm[0, 1] == 1 and cm[2, 0] == 1
    s = scores(cm)
    assert np.isclose(s["iou"][0], 1 / 3) and np.isclose(s["iou"][1], 2 / 3) and s["iou"][2] == 0
    assert np.isclose(s["oa"], 3 / 5)
    iou, f1 = np.array(s["iou"]), np.array(s["f1"])
    assert np.allclose(f1, 2 * iou / (1 + iou))  # формула (2.16)
    assert np.isclose(miou_from_cm(cm), s["miou"])


def test_absent_class_is_nan():
    s = scores(np.array([[5, 0], [0, 0]]))
    assert np.isnan(s["iou"][1]) and s["miou"] == 1.0


def test_boundary_band():
    gt = np.zeros((40, 40), np.uint8)
    gt[:, 20:] = 1
    band = boundary_band(gt, width=5)
    assert band[:, 15:25].all() and not band[:, :15].any() and not band[:, 25:].any()
    pr = gt.copy()
    pr[:, 18:22] = 1 - pr[:, 18:22]  # ошибки только у границы
    st = error_location_stats(error_location_counts(gt, pr, 5))
    assert st["share_of_errors_at_border"] == 1.0 and st["err_rate_interior"] == 0.0


def test_bootstrap():
    rng = np.random.default_rng(1)
    cms = []
    for _ in range(60):
        gt = rng.integers(0, 3, 500)
        pr = np.where(rng.random(500) < 0.8, gt, rng.integers(0, 3, 500))
        cms.append(confusion_matrix(gt, pr, 3))
    cms = np.stack(cms)
    r = bootstrap_miou(cms, 300)
    assert r["ci_low"] <= r["miou"] <= r["ci_high"]
    p = paired_bootstrap(cms, cms, 200)
    assert p["delta"] == 0 and p["p_value"] == 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
