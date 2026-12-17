"""Число снимков, доли пикселей классов (формула 3.1) и веса ENet (таблица 3.1).

    python analyze_dataset.py --data-root /kaggle/input/loveda-dataset --out results
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from dataset import class_pixel_counts, list_pairs
from utils import CLASS_NAMES, CLASS_NAMES_RU, enet_class_weights, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    report = {"n_pairs": {}}
    for split in ["Train", "Val", "Test"]:
        for dom in ["Urban", "Rural"]:
            report["n_pairs"][f"{split}/{dom}"] = len(list_pairs(args.data_root, split, dom))
            n_img = len(list((Path(args.data_root) / split / dom / "images_png").glob("*.png")))
            report["n_pairs"][f"{split}/{dom}_images"] = n_img
    print(report["n_pairs"])

    freqs = {}
    for split in ["Train", "Val"]:
        counts = class_pixel_counts(list_pairs(args.data_root, split, "Urban"))
        freqs[split] = counts / counts.sum()
        report[f"{split}/Urban_pixels"] = counts.tolist()
    w = enet_class_weights(freqs["Train"])
    report["freq_train"], report["freq_val"], report["enet_weights"] = (
        freqs["Train"].tolist(), freqs["Val"].tolist(), w.tolist())
    out = Path(args.out)
    save_json(report, out / "dataset_stats.json")

    with open(out / "class_stats.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["Класс", "Train/Urban, %", "Val/Urban, %", "Отношение Val/Train", "Вес w_c"])
        for i in range(len(CLASS_NAMES)):
            ft, fv = freqs["Train"][i], freqs["Val"][i]
            wr.writerow([CLASS_NAMES_RU[i], f"{100 * ft:.2f}", f"{100 * fv:.2f}", f"{fv / ft:.2f}", f"{w[i]:.2f}"])
    print((out / "class_stats.csv").read_text(encoding="utf-8"))

    # оба домена: доли классов и веса для совместного обучения (Train/Urban + Train/Rural)
    cnt = {}
    for split in ["Train", "Val"]:
        for dom in ["Urban", "Rural"]:
            cnt[f"{split}/{dom}"] = class_pixel_counts(list_pairs(args.data_root, split, dom))
            report[f"{split}/{dom}_pixels"] = cnt[f"{split}/{dom}"].tolist()
    joint = cnt["Train/Urban"] + cnt["Train/Rural"]
    wj = enet_class_weights(joint / joint.sum())
    report["enet_weights_joint"] = wj.tolist()
    save_json(report, out / "dataset_stats.json")
    with open(out / "class_stats_domains.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["Класс"] + [f"{k}, %" for k in cnt] + ["Вес w_c (Urban + Rural)"])
        for i in range(len(CLASS_NAMES)):
            wr.writerow([CLASS_NAMES_RU[i]] + [f"{100 * c[i] / c.sum():.2f}" for c in cnt.values()] + [f"{wj[i]:.2f}"])
    print((out / "class_stats_domains.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
