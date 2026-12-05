"""统一使用 BGR 数组，像素坐标均在 EXIF 转正后定义。"""
#图像输入输出模块
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image(path: Path, side: int = 0) -> np.ndarray:
    with Image.open(path) as im:
        # JPEG 草稿解码仅用整数降采样，再精确缩至所需尺寸。
        w, h = im.size
        scale = min(1, side / max(w, h)) if side else 1
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        if im.getexif().get(274) in (5, 6, 7, 8):
            size = size[::-1]
        if scale < 1:
            im.draft("RGB", (max(1, round(w*scale)), max(1, round(h*scale))))
        oriented = ImageOps.exif_transpose(im).convert("RGB")
        if oriented.size != size:
            oriented = oriented.resize(size, Image.Resampling.LANCZOS)
        return cv2.cvtColor(np.asarray(oriented), cv2.COLOR_RGB2BGR)


def save_image(path: Path, im: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, im)
    if not ok:
        raise OSError(path)
    path.write_bytes(data.tobytes())


def read_rendered_image(path: Path) -> np.ndarray:
    """使用 Python 读取路径，支持 OpenCV 在 Windows 上无法直接打开的非 ASCII 文件名。"""
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"无法解码生成图像：{path}")
    return image


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)

