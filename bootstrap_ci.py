"""Доверительный интервал mIoU и парное сравнение двух запусков по тестовым снимкам.

    python bootstrap_ci.py runs/combo_strong_s42                      # 95 % ДИ одного запуска
    python bootstrap_ci.py runs/combo_strong_s42 runs/combo_basic_s42 # Δ mIoU, ДИ и p-значение
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from metrics import bootstrap_miou, paired_bootstrap


def load(run, tag):
    d = np.load(Path(run) / f"per_image_cm_{tag}.npz", allow_pickle=False)
    return d["cms"], d["images"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tag", default="test")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    cm_a, img_a = load(args.runs[0], args.tag)
    r = bootstrap_miou(cm_a, args.n_boot)
    print(f"{args.runs[0]}: mIoU={r['miou']:.4f}, 95% ДИ [{r['ci_low']:.4f}; {r['ci_high']:.4f}], снимков {r['n_images']}")
    if len(args.runs) > 1:
        cm_b, img_b = load(args.runs[1], args.tag)
        if not np.array_equal(img_a, img_b):
            raise SystemExit("запуски оценены на разных наборах снимков")
        p = paired_bootstrap(cm_a, cm_b, args.n_boot)
        print(f"Δ mIoU (A − B) = {100 * p['delta']:+.2f} п. п., 95% ДИ [{100 * p['ci_low']:+.2f}; "
              f"{100 * p['ci_high']:+.2f}], p = {p['p_value']:.3f}")


if __name__ == "__main__":
    main()
