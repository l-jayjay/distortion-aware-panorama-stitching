"""同一处理尺度下的双向柱面映射，点的最后一维为 (u,v)。"""
import cv2
import numpy as np


def principal(shape: tuple[int,int], center=None) -> np.ndarray:
    h,w = shape[:2]
    return np.array(center if center is not None else ((w-1)/2,(h-1)/2), dtype=float)


def cylindrical_points(points: np.ndarray, f: float, center) -> np.ndarray:
    x,y = (np.asarray(points)-center).T
    return np.column_stack((f*np.arctan(x/f), f*y/np.hypot(x,f))) + center


def inverse_points(points: np.ndarray, f: float, center) -> np.ndarray:
    x,y = (np.asarray(points)-center).T
    angle = x/f
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.column_stack((f*np.tan(angle), y/np.cos(angle))) + center
    out[np.abs(angle)>=np.pi/2] = np.nan
    return out


def cylindrical_image(im: np.ndarray, f: float, center=None) -> tuple[np.ndarray,np.ndarray]:
    h, w = im.shape[:2]
    cx, cy = principal((h, w), center)
    theta = (np.arange(w) - cx) / f
    mx = np.broadcast_to(f * np.tan(theta) + cx, (h, w)).astype(np.float32)
    my = ((np.arange(h)[:, None] - cy) / np.cos(theta) + cy).astype(np.float32)
    valid = (np.abs(theta) < np.pi/2) & (mx >= 0) & (mx <= w-1) & (my >= 0) & (my <= h-1)
    mx[~valid] = -1
    my[~valid] = -1
    return cv2.remap(im, mx, my, cv2.INTER_LINEAR), valid.astype(np.uint8) * 255
