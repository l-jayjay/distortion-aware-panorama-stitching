from fractions import Fraction
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt

from src.common.geometry import fit,apply_h,GeometryError
from src.common.projection import cylindrical_points,inverse_points,principal
from src.common.image_io import table,save_json


def focal_prior(shape, meta, cfg):
    available = [Fraction(str(row["FocalLengthIn35mmFilm"])) for row in meta
                 if row.get("FocalLengthIn35mmFilm") not in (None, "", "0", 0)]
    values = set(available)
    if len(values) == 1 and len(available) == len(meta) and available[0] > 0:
        focal = float(available[0]) * np.hypot(*shape) / np.hypot(36, 24)
        return focal, "JPG EXIF 35mm diagonal equivalent"
    return shape[1]/(2*np.tan(np.deg2rad(cfg["assumed_hfov"]/2))), "assumed horizontal FOV"


def camera_estimate(shape: tuple[int, int], focal: float, center=None) -> dict:
    h, w = shape
    cx, cy = principal(shape, center)
    # 像素边界位于首末像素中心外半个像素处，兼容偏心主点。
    def fov(length, c):
        return float(np.rad2deg(np.arctan((c+.5)/focal)+np.arctan((length-c-.5)/focal)))
    return dict(width=w, height=h, f_px=focal,
                K=[[focal, 0, cx], [0, focal, cy], [0, 0, 1]],
                theoretical_hfov_deg=fov(w, cx), theoretical_vfov_deg=fov(h, cy))


def search(obs,meta,out:Path,center=None):
    cfg=obs.cfg
    ref=obs.feature(len(meta)//2).shape
    prior,source=focal_prior(ref,meta,cfg)
    candidates = [prior * factor for factor in cfg["factors"]]
    if not candidates or not all(0 < f < np.inf for f in candidates):
        raise ValueError("请检查视场角和焦距倍率，候选像素焦距必须是有限正数")
    save_json(out/"focal_search/initial_camera.json",dict(prior_source=source,**camera_estimate(ref,prior,center)))
    details=[]
    rows=[]
    for factor, f in zip(cfg["factors"], candidates):
        for i in range(len(meta)-1):
            p,q,_,_=obs.match(i,i+1)
            if len(p)<25:
                continue
            a,b=obs.feature(i).shape,obs.feature(i+1).shape
            ca,cb=principal(a,center),principal(b,center)
            # 同一候选内、不同候选间固定点划分；奇偶图对另行分组。
            perm=np.random.default_rng(cfg["seed"]+i).permutation(len(p))
            test,train=np.split(perm,[max(5,len(p)//5)])
            pc,qc=cylindrical_points(p,f,ca),cylindrical_points(q,f,cb)
            try:
                h,m,_=fit(pc[train],qc[train],"translation",cfg["ransac"],cfg["seed"])
            except GeometryError:
                continue
            pred=inverse_points(apply_h(pc[test],h),f,cb)
            error=np.linalg.norm(pred-q[test],axis=1)
            error[~np.isfinite(error)]=1e6
            details.append(dict(factor=factor,f_px=f,left=i+1,right=i+2,subset="select" if i%2==0 else "verify",
                n_train=len(train),n_test=len(test),estimated_camera_yaw_deg=float(np.rad2deg(-h[0,2]/f)),
                train_inlier_ratio=float(m.mean()),test_median_raw_px=float(np.median(error)),
                test_within=float((error<=cfg["ransac"]).mean())))
        record=dict(factor=factor,initial_px=prior,prior_source=source,f_px=f,
                    angular_width_deg=float(np.rad2deg(2*np.arctan(ref[1]/(2*f)))),
                    projected_width_fraction=float(2*f*np.arctan(ref[1]/(2*f))/ref[1]))
        for subset in ("select","verify"):
            entries=[d for d in details if d["factor"]==factor and d["subset"]==subset]
            if not entries:
                raise GeometryError("焦距搜索缺少有效图对")
            for field in ("test_median_raw_px","test_within","train_inlier_ratio"):
                record[subset+"_"+field]=float(np.median([d[field] for d in entries]))
        rows.append(record)
    best=min(rows,key=lambda r:(r["select_test_median_raw_px"],-r["select_test_within"]))
    table(out/"metrics/focal_search.csv",rows)
    table(out/"focal_search/by_pair.csv",details)
    save_json(out/"focal_search/selected.json",best)
    fig,ax=plt.subplots(1,2,figsize=(9,3.5))
    for subset in ("select","verify"):
        for axis,field in zip(ax,["test_median_raw_px","test_within"]):
            axis.plot([r["f_px"] for r in rows],[r[subset+"_"+field] for r in rows],"o-",label=subset)
            axis.set_xlabel("Focal length (processing pixels)")
            axis.legend()
    ax[0].set_ylabel("Median held-out error (source px)")
    ax[1].set_ylabel("Held-out fraction within threshold")
    fig.tight_layout()
    fig.savefig(out/"focal_search/search.png",dpi=145)
    plt.close(fig)
    return float(best["f_px"])

