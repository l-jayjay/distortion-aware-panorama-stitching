import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .image_io import load_image


@dataclass
class Features:
    shape: tuple[int,int]
    pts: np.ndarray
    desc: np.ndarray
    seconds: float


class Observations:
    """每个运行、每种分辨率独立缓存坐标与描述子，不驻留照片。"""
    def __init__(self, paths: list[Path], side: int, config: dict):
        self.paths, self.side, self.cfg = paths, side, config
        self.features = {}
        self.pairs = {}

    def feature(self, i: int) -> Features:
        if i not in self.features:
            im = load_image(self.paths[i], self.side)
            start = time.perf_counter()
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            count = self.cfg["max_features"]
            detector = cv2.ORB_create(count) if self.cfg["feature"]=="ORB" else cv2.SIFT_create(count)
            keys,desc = detector.detectAndCompute(gray,None)
            pts = np.float64([p.pt for p in keys]).reshape(-1,2)
            self.features[i] = Features(gray.shape,pts,desc,time.perf_counter()-start)
        return self.features[i]

    def match(self, i: int, j: int) -> tuple:
        if (i,j) not in self.pairs:
            a,b = self.feature(i),self.feature(j)
            start = time.perf_counter()
            norm = cv2.NORM_HAMMING if self.cfg["feature"]=="ORB" else cv2.NORM_L2
            bf = cv2.BFMatcher(norm)
            def filtered(q,t):
                if q is None or t is None or len(t) < 2:
                    return {}
                return {
                    best.queryIdx: best.trainIdx
                    for best, second in bf.knnMatch(q, t, k=2)
                    if best.distance < self.cfg["ratio"] * second.distance
                }
            forward,reverse = filtered(a.desc,b.desc), filtered(b.desc,a.desc)
            pairs = [(x,y) for x,y in forward.items() if reverse.get(y)==x]
            left,right = np.asarray(pairs,dtype=int).reshape(-1,2).T
            counts = dict(kp_left=len(a.pts),kp_right=len(b.pts), candidates=len(a.pts) if len(b.pts)>=2 else 0,
                          ratio_matches=len(forward),mutual=len(left))
            self.pairs[i,j] = a.pts[left], b.pts[right], counts, time.perf_counter()-start
        return self.pairs[i,j]

