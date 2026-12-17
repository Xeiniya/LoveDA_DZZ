"""Итоговая оценка запуска на тестовой части: метрики, ошибки у границ, бутстрэп-интервал, рисунки.

    python evaluate.py --run runs/combo_strong_s42 --overlap 256 [--tta]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from dataset import list_pairs, read_image, read_mask
from inference import load_model, predict_full
from metrics import bootstrap_miou, confusion_matrix, error_location_counts, error_location_stats, scores
from plots import plot_confusion, plot_examples, plot_history
from utils import CLASS_NAMES, load_json, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--pairs", default=None,
                    help="оценка на другой части набора, напр. Val/Rural (проверка обобщающей способности)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--overlap", type=int, default=None)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--border-width", type=int, default=5)
    ap.add_argument("--n-examples", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run = Path(args.run)
    model, cfg = load_model(str(run / args.ckpt), args.device)
    overlap = cfg.get("eval_overlap", 256) if args.overlap is None else args.overlap
    tta = args.tta or cfg.get("eval_tta", False)
    if args.pairs:
        split_name, domain = args.pairs.split("/")
        pairs = list_pairs(args.data_root or cfg["data_root"], split_name, domain)
        images = [p[0] for p in pairs]
        args.split = f"{split_name}{domain}"
    else:
        images = load_json(run / "splits.json")[args.split]
    masks = [p.replace("images_png", "masks_png") for p in images]

    cms, loc = [], np.zeros(4, np.int64)
    err_rates = []
    for k, (ip, mp) in enumerate(zip(images, masks)):
        img, gt = read_image(ip), read_mask(mp)
        pred = predict_full(model, img, cfg["tile"], overlap, args.device, tta=tta).argmax(0).astype(np.uint8)
        cm = confusion_matrix(gt, pred)
        cms.append(cm)
        loc += error_location_counts(gt, pred, args.border_width)
        valid = cm.sum()
        err_rates.append(1 - np.trace(cm) / valid if valid else 0.0)
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(images)}")

    cms = np.stack(cms)
    total = cms.sum(0)
    res = scores(total)
    res["per_class"] = {n: {"iou": res["iou"][i], "f1": res["f1"][i], "precision": res["precision"][i],
                            "recall": res["recall"][i], "gt_share": res["gt_share"][i],
                            "pred_share": res["pred_share"][i]} for i, n in enumerate(CLASS_NAMES)}
    res["errors_location"] = error_location_stats(loc)
    res["bootstrap_95ci"] = bootstrap_miou(cms)
    res.update({"split": args.split, "overlap": overlap, "tta": tta, "ckpt": args.ckpt, "name": cfg["name"],
                "seed": cfg["seed"], "n_images": len(images)})
    tag = f"{args.split}{'_tta' if tta else ''}"
    save_json(res, run / f"metrics_{tag}.json")
    np.savez_compressed(run / f"per_image_cm_{tag}.npz", cms=cms, images=np.array(images))

    plot_confusion(total, str(run / f"confusion_{tag}.png"))
    if (run / "history.json").exists():
        plot_history(load_json(run / "history.json"), str(run / "history.png"))
    rng = np.random.default_rng(0)
    for kind, idx in [("random", rng.choice(len(images), args.n_examples, replace=False)),
                      ("worst", np.argsort(err_rates)[::-1][: args.n_examples])]:
        samples = []
        for i in idx:
            img, gt = read_image(images[i]), read_mask(masks[i])
            pr = predict_full(model, img, cfg["tile"], overlap, args.device, tta=tta).argmax(0).astype(np.uint8)
            samples.append((img, gt, pr))
        plot_examples(samples, str(run / f"examples_{kind}_{tag}.png"))

    ci = res["bootstrap_95ci"]
    print(f"mIoU={res['miou']:.4f} [{ci['ci_low']:.4f}; {ci['ci_high']:.4f}]  mF1={res['mf1']:.4f}  OA={res['oa']:.4f}")


if __name__ == "__main__":
    main()
