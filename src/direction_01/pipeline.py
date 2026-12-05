from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.common.blending import blend
from src.common.geometry import fit,check_pair,GeometryError,canvas,apply_h,compose_transforms
from src.common.projection import principal,cylindrical_image,cylindrical_points,inverse_points
from src.common.image_io import load_image,save_image,save_json
from src.common.visualization import match_picture,aligned_preview
from src.common.evaluation import stats


def run(obs, ids, out:Path, method:str, model:str, focal:float, center=None):
    t0=perf_counter()
    cfg=obs.cfg
    shapes=[obs.feature(i).shape for i in ids]
    feature_s=sum(obs.feature(i).seconds for i in ids)
    tag="cylindrical" if method=="cylindrical" else "planar"
    is_cyl=tag=="cylindrical"
    row=dict(method=method,model=model,requested=len(ids),used=0,status="failed",feature_s=feature_s,
             f_px=focal if is_cyl else None)
    pair_rows=[]
    transforms=[]
    all_errors=[]
    all_raw=[]
    pair_elapsed=0.
    match_s=0.
    draw_s=0.
    out.mkdir(parents=True,exist_ok=True)

    def layer(i):
        im=load_image(obs.paths[i],obs.side)
        if is_cyl:
            return cylindrical_image(im,focal,center)
        return im,np.full(im.shape[:2],255,np.uint8)

    try:
        for i,j in zip(ids,ids[1:]):
            p,q,counts,dt=obs.match(i,j)
            match_s+=dt
            raw_p,raw_q=p,q
            begin=perf_counter()
            ca,cb=principal(obs.feature(i).shape,center),principal(obs.feature(j).shape,center)
            if is_cyl:
                p,q=cylindrical_points(p,focal,ca),cylindrical_points(q,focal,cb)
            pr=dict(left=i+1,right=j+1,**counts)
            pair_rows.append(pr)
            h,mask,errors=fit(p,q,model,cfg["ransac"],cfg["seed"])
            raw_pred=apply_h(p,h)
            if is_cyl:
                raw_pred=inverse_points(raw_pred,focal,cb)
            raw_e=np.linalg.norm(raw_pred-raw_q,axis=1)
            pr.update(inliers=int(mask.sum()),inlier_ratio=float(mask.mean()),**stats(errors[mask]),
                raw_median_inlier_px=float(np.median(raw_e[mask])) if mask.any() else None,
                raw_median_all_px=float(np.median(raw_e)) if np.isfinite(raw_e).all() else None)
            all_errors.extend(errors[mask])
            all_raw.extend(raw_e[mask])
            transforms.append(h)
            pair_elapsed+=perf_counter()-begin
            rejected=None
            try:
                check_pair(mask,errors,cfg,cfg["ransac"])
                if model=="similarity" and not (0.90<=np.hypot(*h[:2,0])<=1.10 and abs(np.arctan2(h[1,0],h[0,0]))<=np.deg2rad(12)):
                    raise GeometryError("相似变换单步尺度或旋转超出约束")
            except GeometryError as exc:
                rejected=str(exc)
            pr["status"]="failed" if rejected else "ok"
            if i==ids[len(ids)//2-1] or rejected:
                a,_=layer(i)
                b,_=layer(j)
                stem=f"{i+1:02}-{j+1:02}"
                save_image(out/f"matches_{stem}.jpg",match_picture(a,b,p,q,mask))
                save_image(out/f"align_{stem}.jpg",aligned_preview(a,b,h))
            if rejected:
                raise GeometryError(f"{i+1:02}→{j+1:02} {rejected}")
        begin=perf_counter()
        global_h=compose_transforms(transforms)
        save_json(out/"anchor.json",dict(ids=[i+1 for i in ids],shapes=shapes,matrices=[t.tolist() for t in global_h]))
        size,matrices=canvas(shapes,global_h,cfg)
        pair_elapsed+=perf_counter()-begin
        begin=perf_counter()
        result,mask,matrices=blend((layer(i) for i in ids),size,matrices,cfg["blend_width"])
        draw_s=perf_counter()-begin
        save_image(out/"panorama.jpg",result)
        save_image(out/"mask.png",mask)
        save_json(out/"geometry.json",dict(ids=[i+1 for i in ids],source_shapes=shapes,
            focal=focal if is_cyl else None,principal=center,matrices=[t.tolist() for t in matrices]))
        row.update(status="ok",used=len(ids),width=result.shape[1],height=result.shape[0],
                   valid_fraction=float(np.count_nonzero(mask)/mask.size))
    except GeometryError as exc:
        row["reason"]=str(exc)
    row.update(candidates=sum(r["candidates"] for r in pair_rows),mutual=sum(r["mutual"] for r in pair_rows),
        inliers=len(all_errors),**stats(all_errors),align_s=pair_elapsed+match_s,warp_blend_s=draw_s,
        wall_s=perf_counter()-t0)
    if row["mutual"]:
        row["inlier_ratio"]=len(all_errors)/row["mutual"]
    if all_raw and np.isfinite(all_raw).all():
        row["raw_median_inlier_px"]=float(np.median(all_raw))
    save_json(out/"run.json",dict(summary=row,pairs=pair_rows,adjacent=[t.tolist() for t in transforms]))
    return row,pair_rows

