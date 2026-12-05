import cv2
import numpy as np

from .geometry import corners,apply_h


def stats(values) -> dict:
    if not len(values):
        return {}
    return dict(mean_px=float(np.mean(values)),median_px=float(np.median(values)),p90_px=float(np.percentile(values,90)))


def grid_count(p,shape) -> int:
    h,w=shape
    cells=np.clip((p/[w,h]*4).astype(int),0,3)
    return len(np.unique(cells,axis=0))


def overlap(h,left,right) -> float | None:
    c=corners(left)
    z=c@h[2,:2]+h[2,2]
    if z.min()*z.max()<=0:
        return None
    q=apply_h(c,h).astype(np.float32)
    ref=corners(right).astype(np.float32)
    if not cv2.isContourConvex(q):
        return None
    area,_=cv2.intersectConvexConvex(q,ref)
    return float(np.clip(area/cv2.contourArea(ref),0,1))

