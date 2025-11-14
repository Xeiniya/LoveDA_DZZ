"""Рисунки для пояснительной записки: подписи на русском, читаемый размер шрифта."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from utils import CLASS_NAMES_RU, PALETTE, colorize

plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "savefig.dpi": 200})


def plot_confusion(cm: np.ndarray, path: str) -> None:
    """Матрица ошибок, нормированная по строкам (по истинному классу)."""
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cmn)):
        for j in range(len(cmn)):
            ax.text(j, i, f"{cmn[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=11,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(cmn)), CLASS_NAMES_RU, rotation=40, ha="right")
    ax.set_yticks(range(len(cmn)), CLASS_NAMES_RU)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_history(history: list[dict], path: str) -> None:
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.plot(ep, [h["train_loss"] for h in history], "o-", label="обучающая")
    a1.plot(ep, [h["val_loss"] for h in history], "s-", label="валидационная")
    a1.set_xlabel("Эпоха"); a1.set_ylabel("Значение функции потерь"); a1.legend(); a1.grid(alpha=0.3)
    a2.plot(ep, [h["val_miou"] for h in history], "o-", label="mIoU")
    a2.plot(ep, [h["val_mf1"] for h in history], "s-", label="mF1")
    a2.plot(ep, [h["val_oa"] for h in history], "^-", label="OA")
    a2.set_xlabel("Эпоха"); a2.set_ylabel("Метрика (валидация)"); a2.legend(); a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_examples(samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]], path: str) -> None:
    """samples: [(снимок RGB, эталон, предсказание)]; 4 столбца с заголовками и легендой."""
    n = len(samples)
    fig, axes = plt.subplots(n, 4, figsize=(13, 3.3 * n), squeeze=False)
    titles = ["Снимок", "Эталон", "Предсказание", "Ошибки"]
    for r, (img, gt, pr) in enumerate(samples):
        err = np.full(gt.shape + (3,), 255, np.uint8)
        err[(gt != pr) & (gt != 255)] = (220, 0, 0)
        err[gt == 255] = (0, 0, 0)
        for c, pic in enumerate([img, colorize(gt), colorize(pr), err]):
            axes[r, c].imshow(pic)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(titles[c])
    handles = [Patch(facecolor=PALETTE[i] / 255, edgecolor="k", label=CLASS_NAMES_RU[i]) for i in range(len(PALETTE))]
    handles.append(Patch(facecolor="black", label="Без разметки"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)
