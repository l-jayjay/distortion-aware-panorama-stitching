import cv2
import numpy as np


class GeometryError(ValueError):
    pass


def compose_transforms(adjacent: list[np.ndarray]) -> list[np.ndarray]:
    """将左图到右图的相邻变换统一到中间一帧。"""
    count = len(adjacent) + 1
    anchor = count // 2
    transforms = [np.eye(3, dtype=np.float64) for _ in range(count)]

    def normalize(matrix: np.ndarray) -> np.ndarray:
        if not np.isfinite(matrix).all() or matrix[2, 2] == 0:
            raise GeometryError("累计变换无法归一化")
        return matrix / matrix[2, 2]

    for index in range(anchor - 1, -1, -1):
        transforms[index] = normalize(transforms[index + 1] @ adjacent[index])
    for index in range(anchor + 1, count):
        try:
            inverse = np.linalg.inv(adjacent[index - 1])
        except np.linalg.LinAlgError as exc:
            raise GeometryError(f"第 {index}、{index+1} 张图之间的变换不可逆") from exc
        transforms[index] = normalize(transforms[index - 1] @ inverse)
    return transforms


def apply_h(p: np.ndarray, h: np.ndarray) -> np.ndarray:
    q = np.column_stack((p,np.ones(len(p)))) @ h.T
    return q[:,:2]/q[:,2:]


def corners(shape) -> np.ndarray:
    h,w = shape[:2]
    return np.float64([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])


def fit(p: np.ndarray, q: np.ndarray, model: str, tol: float, seed: int):
    if len(p)<4:
        raise GeometryError(f"仅 {len(p)} 个互检点")
    cv2.setRNGSeed(seed)
    if model=="homography":
        h,m = cv2.findHomography(p,q,cv2.RANSAC,tol)
    elif model=="similarity":
        a,m = cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=tol)
        h = None if a is None else np.vstack((a,[0,0,1]))
    elif model=="translation":
        delta = q-p
        ids = np.random.default_rng(seed).choice(len(p),min(256,len(p)),replace=False)
        consensus = np.linalg.norm(delta[None,:,:]-delta[ids,None,:],axis=2)<=tol
        shift = np.median(delta[consensus[consensus.sum(1).argmax()]],axis=0)
        h = np.eye(3)
        h[:2,2] = shift
        m = np.linalg.norm(delta-shift,axis=1)<=tol
    else:
        raise ValueError(model)
    if h is None or m is None or not np.isfinite(h).all() or np.linalg.cond(h)>1e8:
        raise GeometryError("单对变换奇异或条件数过高")
    return h,m.ravel().astype(bool),np.linalg.norm(apply_h(p,h)-q,axis=1)


def pair_problem(mask, errors, cfg) -> str | None:
    n = int(mask.sum())
    if n<cfg["min_inliers"] or n/len(mask)<cfg["min_ratio"]:
        return f"内点不足 {n}/{len(mask)}，阈值 {cfg['min_inliers']} 点及 {cfg['min_ratio']:.0%}"
    if np.median(errors[mask]) > cfg["ransac"] * 2.5 / 3:
        return "内点中位误差超限"
    return None


def canvas(shapes: list, transforms: list, cfg: dict):
    bounds = []
    for k,(shape,h) in enumerate(zip(shapes,transforms)):
        p = corners(shape)
        z = p@h[2,:2]+h[2,2]
        if not np.isfinite(h).all() or z.min()*z.max()<=0 or np.min(np.abs(z))<1e-7:
            raise GeometryError(f"第 {k+1} 层齐次分母跨零或接近零，四角 z={z.round(4).tolist()}")
        q = apply_h(p,h)
        if not np.isfinite(q).all() or np.max(np.ptp(q,axis=0))>max(shape)*cfg["max_span"]:
            raise GeometryError(f"第 {k+1} 层投影跨度异常 {np.ptp(q,axis=0).round().tolist()}")
        bounds.append(q)
    all_points = np.concatenate(bounds)
    low = np.floor(all_points.min(0))
    w,h = (np.ceil(all_points.max(0))-low+1).astype(int)
    if max(w,h)>cfg["max_side"] or w*h>cfg["max_pixels"]:
        raise GeometryError(f"画布 {w}×{h} 超过安全预算 {cfg['max_pixels']} px / 单边 {cfg['max_side']}")
    shift = np.eye(3)
    shift[:2,2] = -low
    return (int(w),int(h)), [shift@t for t in transforms]

