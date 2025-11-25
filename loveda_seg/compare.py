"""Сводка запусков: среднее ± выборочное СКО по seed, IoU по классам (таблицы 3.3–3.5).

    python compare.py --runs runs --tag test --out results
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from utils import CLASS_NAMES, CLASS_NAMES_RU, load_json


def fmt(vals, digits=3):
    vals = np.asarray(vals, float)
    if len(vals) == 1:
        return f"{vals[0]:.{digits + 1}f}"
    return f"{vals.mean():.{digits}f} ± {vals.std(ddof=1):.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tag", default="test")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    groups = defaultdict(list)
    for f in sorted(Path(args.runs).glob(f"*/metrics_{args.tag}.json")):
        m = load_json(f)
        summ = f.parent / "train_summary.json"
        m["best_val_miou"] = load_json(summ)["best_val_miou"] if summ.exists() else float("nan")
        groups[m["name"]].append(m)
    if not groups:
        raise SystemExit("нет файлов metrics_*.json")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, ms in sorted(groups.items()):
        ms = sorted(ms, key=lambda m: m["seed"])
        rows.append({
            "config": name, "n_runs": len(ms), "seeds": "/".join(str(m["seed"]) for m in ms),
            "mIoU": fmt([m["miou"] for m in ms]), "mF1": fmt([m["mf1"] for m in ms]), "OA": fmt([m["oa"] for m in ms]),
            "mIoU_by_seed": " / ".join(f"{m['miou']:.3f}" for m in ms),
            "val_mIoU": fmt([m["best_val_miou"] for m in ms]),
            **{f"IoU_{c}": fmt([m["iou"][i] for m in ms]) for i, c in enumerate(CLASS_NAMES)},
        })

    with open(out / f"summary_{args.tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    head = ["Конфигурация", "n", "mIoU", "mF1", "OA", "mIoU по seed", "Вал. mIoU"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append(f"| {r['config']} | {r['n_runs']} | {r['mIoU']} | {r['mF1']} | {r['OA']} | {r['mIoU_by_seed']} | {r['val_mIoU']} |")
    lines += ["", "| Класс | " + " | ".join(r["config"] for r in rows) + " |", "|" + "---|" * (len(rows) + 1)]
    for i, c in enumerate(CLASS_NAMES):
        lines.append(f"| {CLASS_NAMES_RU[i]} | " + " | ".join(r[f"IoU_{c}"] for r in rows) + " |")
    lines += ["", "Среднее ± выборочное СКО (ddof=1) по seed; для одиночных запусков — одно значение."]
    (out / f"summary_{args.tag}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
