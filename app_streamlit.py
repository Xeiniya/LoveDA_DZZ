"""Streamlit-приложение для проверки модели сегментации на одном снимке.

Запуск:  streamlit run app_streamlit.py
Модель:  файл best.pt рядом с приложением или путь в переменной окружения MODEL_CKPT.
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

from inference import load_model, predict_full
from utils import CLASS_NAMES_RU, NUM_CLASSES, PALETTE, colorize

DEFAULT_CKPT = os.environ.get("MODEL_CKPT", str(Path(__file__).with_name("best.pt")))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner="Загрузка модели…")
def get_model(path: str):
    return load_model(path, DEVICE)


def read_upload(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("не удалось прочитать файл как изображение")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def pad_for_model(img: np.ndarray, tile: int = 512):
    """Дополняет снимок отражением до размера не меньше окна и кратного 32."""
    h, w = img.shape[:2]
    H = max(tile, int(np.ceil(h / 32) * 32))
    W = max(tile, int(np.ceil(w / 32) * 32))
    if (H, W) == (h, w):
        return img, (h, w)
    return cv2.copyMakeBorder(img, 0, H - h, 0, W - w, cv2.BORDER_REFLECT_101), (h, w)


def png_bytes(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


st.set_page_config(page_title="Сегментация снимков ДЗЗ", layout="wide")
st.title("Семантическая сегментация снимков ДЗЗ")
st.caption("U-Net + ResNet-34, обучение на снимках LoveDA (Urban + Rural), 7 классов земного покрова")

with st.sidebar:
    st.header("Параметры")
    ckpt = st.text_input("Файл модели (best.pt)", DEFAULT_CKPT)
    overlap = st.selectbox("Перекрытие окон, пикселей", [256, 128, 0], index=0,
                           help="При перекрытии 256 предсказания на стыках окон усредняются, швов нет")
    tta = st.checkbox("Усреднение по отражениям (TTA)", help="Немного точнее, примерно в 3 раза медленнее")
    alpha = st.slider("Непрозрачность маски", 0.0, 1.0, 0.5, 0.05)
    st.markdown("**Классы**")
    for name, rgb in zip(CLASS_NAMES_RU, PALETTE):
        st.markdown(f"<span style='display:inline-block;width:14px;height:14px;background:rgb{tuple(int(v) for v in rgb)};"
                    f"border:1px solid #888;margin-right:6px'></span>{name}", unsafe_allow_html=True)

if not Path(ckpt).exists():
    st.error(f"Файл модели не найден: {ckpt}")
    st.stop()
model, cfg = get_model(ckpt)
st.sidebar.caption(f"Устройство: {DEVICE.upper()}; обучение: {'Urban + Rural' if cfg.get('add_rural') else 'Urban'}")

up = st.file_uploader("Снимок (PNG, JPEG, TIFF; RGB)", type=["png", "jpg", "jpeg", "tif", "tiff"])
if up is None:
    st.info("Загрузите снимок, например любой файл из папки LoveDA Val/Urban/images_png или Val/Rural/images_png.")
    st.stop()

try:
    img = read_upload(up.getvalue())
except ValueError as e:
    st.error(str(e))
    st.stop()

padded, (h, w) = pad_for_model(img, cfg.get("tile", 512))
t0 = time.time()
with st.spinner("Сегментация…"):
    probs = predict_full(model, padded, cfg.get("tile", 512), overlap, DEVICE, tta=tta)
mask = probs.argmax(0)[:h, :w].astype(np.uint8)
elapsed = time.time() - t0

color = colorize(mask)
overlay = (img * (1 - alpha) + color * alpha).astype(np.uint8)

c1, c2 = st.columns([3, 2])
with c1:
    tab1, tab2, tab3 = st.tabs(["Наложение", "Маска", "Снимок"])
    tab1.image(overlay, use_container_width=True)
    tab2.image(color, use_container_width=True)
    tab3.image(img, use_container_width=True)
    st.caption(f"{w}×{h} пикселей, {elapsed:.2f} с на {DEVICE.upper()}")
with c2:
    st.subheader("Доли классов")
    counts = np.bincount(mask.ravel(), minlength=NUM_CLASSES)
    shares = 100 * counts / counts.sum()
    order = np.argsort(-shares)
    st.dataframe({"Класс": [CLASS_NAMES_RU[i] for i in order], "Доля, %": [round(float(shares[i]), 1) for i in order]},
                 hide_index=True, use_container_width=True)
    st.bar_chart({CLASS_NAMES_RU[i]: float(shares[i]) for i in order}, horizontal=True)
    st.download_button("Скачать маску (PNG)", png_bytes(color), file_name=Path(up.name).stem + "_mask.png",
                       mime="image/png")
