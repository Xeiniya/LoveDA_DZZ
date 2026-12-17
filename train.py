"""Обучение U-Net (SMP) на LoveDA.

Примеры:
    python train.py --loss combo --aug strong --seed 42
    python train.py --loss ce --aug basic --seed 1 --name ce_basic
    python train.py --val-source val_half            # выбор эпохи и итоговая оценка на разных половинах Val/Urban
    python train.py --tile-mode random               # случайные окна вместо фиксированной сетки
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import LoveDATiles, class_pixel_counts, get_transforms, list_pairs, split_pairs
from inference import build_model
from losses import build_loss
from metrics import scores
from utils import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES, enet_class_weights, load_json, save_json, seed_everything


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    for key, typ in [("data_root", str), ("out_dir", str), ("encoder", str), ("loss", str), ("aug", str),
                     ("alpha", float), ("epochs", int), ("batch_size", int), ("lr", float), ("seed", int),
                     ("split_seed", int), ("tile_mode", str), ("val_source", str), ("name", str), ("workers", int)]:
        ap.add_argument("--" + key.replace("_", "-"), dest=key, type=typ, default=None)
    ap.add_argument("--add-rural", dest="add_rural", action="store_true", default=None)
    ap.add_argument("--oversample", dest="oversample", type=float, default=None,
                    help="alpha: вес тайла 1 + alpha * доля класса (0 = выключено)")
    ap.add_argument("--oversample-class", dest="oversample_class", type=str, default=None)
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=None)
    args = ap.parse_args()
    cfg = load_json(args.config)
    cfg.update({k: v for k, v in vars(args).items() if v is not None and k != "config"})
    if not cfg.get("name"):
        enc = "" if cfg["encoder"] == "resnet34" else "_" + cfg["encoder"].replace("resnet", "r")
        cfg["name"] = f"{cfg['loss']}_{cfg['aug']}{enc}" + ("_joint" if cfg.get("add_rural") else "")
    cfg["run_name"] = f"{cfg['name']}_s{cfg['seed']}"
    return cfg


def make_splits(cfg):
    root, dom = cfg["data_root"], cfg["domain"]
    train_all = list_pairs(root, "Train", dom)
    test_all = list_pairs(root, "Val", dom)
    if not train_all or not test_all:
        raise RuntimeError(f"не найдены пары снимок–маска в {root}")
    if cfg["val_source"] == "train_split":
        train, val = split_pairs(train_all, cfg["val_frac"], cfg["split_seed"])
        test = test_all
    elif cfg["val_source"] == "val_half":
        # Val/Urban делится пополам: одна половина — выбор эпохи/конфигурации, другая — итоговая оценка
        train = train_all
        test, val = split_pairs(test_all, 0.5, cfg["split_seed"])
    else:
        raise ValueError(cfg["val_source"])
    if cfg.get("add_rural"):
        # совместное обучение: сельские снимки делятся так же, 90 % в обучение и 10 % в валидацию
        rural_train, rural_val = split_pairs(list_pairs(root, "Train", "Rural"), cfg["val_frac"], cfg["split_seed"])
        train, val = train + rural_train, val + rural_val
    return {"train": train, "val": val, "test": test}


@torch.no_grad()
def validate(model, loader, criterion, device, amp):
    model.eval()
    cm = torch.zeros(NUM_CLASSES * NUM_CLASSES, dtype=torch.int64, device=device)
    loss_sum, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        n += x.size(0)
        pred = logits.argmax(1)
        valid = y != IGNORE_INDEX
        cm += torch.bincount(NUM_CLASSES * y[valid] + pred[valid], minlength=NUM_CLASSES**2)
    s = scores(cm.view(NUM_CLASSES, NUM_CLASSES).cpu().numpy())
    return loss_sum / max(n, 1), s


def main():
    cfg = parse_args()
    seed_everything(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = bool(cfg["amp"]) and device == "cuda"
    run_dir = Path(cfg["out_dir"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    splits = make_splits(cfg)
    save_json({k: [p[0] for p in v] for k, v in splits.items()}, run_dir / "splits.json")
    print({k: len(v) for k, v in splits.items()})

    counts = class_pixel_counts(splits["train"])
    freq = counts / counts.sum()
    weights = enet_class_weights(freq)
    cfg["class_freq"] = dict(zip(CLASS_NAMES, np.round(freq, 6).tolist()))
    cfg["class_weights"] = dict(zip(CLASS_NAMES, np.round(weights, 4).tolist()))
    save_json(cfg, run_dir / "config.json")

    g = torch.Generator().manual_seed(cfg["seed"])
    train_ds = LoveDATiles(splits["train"], cfg["tile"], cfg["overlap"], get_transforms(cfg["aug"]),
                           mode=cfg["tile_mode"], crops_per_image=cfg["crops_per_image"])
    val_ds = LoveDATiles(splits["val"], cfg["tile"], 0, get_transforms("none"), mode="grid")
    sampler = None
    alpha = float(cfg.get("oversample") or 0)
    if alpha > 0:
        from torch.utils.data import WeightedRandomSampler
        from sampler import class_fraction_per_tile, effective_share, tile_weights
        cname = cfg.get("oversample_class") or "agriculture"
        frac = class_fraction_per_tile(train_ds, cname)
        sampler = WeightedRandomSampler(torch.tensor(tile_weights(frac, alpha), dtype=torch.double),
                                        num_samples=len(train_ds), replacement=True, generator=g)
        cfg["oversample_effective_share"] = effective_share(frac, alpha)
        print(f"oversampling {cname}: alpha={alpha}, доля класса в батчах "
              f"{100 * frac.mean():.2f}% -> {100 * cfg['oversample_effective_share']:.2f}%")
        save_json(cfg, run_dir / "config.json")
    train_dl = DataLoader(train_ds, cfg["batch_size"], shuffle=sampler is None, sampler=sampler,
                          num_workers=cfg["workers"], pin_memory=True, drop_last=True, generator=g,
                          persistent_workers=cfg["workers"] > 0)
    val_dl = DataLoader(val_ds, cfg["batch_size"], shuffle=False, num_workers=cfg["workers"], pin_memory=True)

    model = build_model(cfg["encoder"], weights="imagenet").to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"обучаемых параметров: {n_params / 1e6:.1f} млн")
    w_t = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = build_loss(cfg["loss"], w_t, cfg["alpha"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    history, best = [], -1.0
    t_start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        lr_epoch = optimizer.param_groups[0]["lr"]  # скорость обучения, с которой реально шла эпоха
        t0, loss_sum, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * x.size(0)
            n += x.size(0)
        scheduler.step()

        val_loss, s = validate(model, val_dl, criterion, device, amp)
        rec = {"epoch": epoch, "lr": lr_epoch, "train_loss": loss_sum / n, "val_loss": val_loss,
               "val_miou": s["miou"], "val_mf1": s["mf1"], "val_oa": s["oa"], "time_s": time.time() - t0}
        history.append(rec)
        save_json(history, run_dir / "history.json")
        state = {"model": model.state_dict(), "config": cfg, "epoch": epoch, "val_miou": s["miou"]}
        if s["miou"] > best:
            best = s["miou"]
            torch.save(state, run_dir / "best.pt")
        torch.save(state, run_dir / "last.pt")
        print(f"[{epoch:02d}] lr={lr_epoch:.2e} train={rec['train_loss']:.4f} val={val_loss:.4f} "
              f"mIoU={s['miou']:.4f} ({rec['time_s']:.0f} c)")

    save_json({"best_val_miou": best, "best_epoch": int(np.argmax([h["val_miou"] for h in history]) + 1),
               "total_min": (time.time() - t_start) / 60, "n_params": n_params}, run_dir / "train_summary.json")


if __name__ == "__main__":
    main()
