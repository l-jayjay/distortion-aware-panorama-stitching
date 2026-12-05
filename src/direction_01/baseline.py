from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch
import os
from pathlib import Path
import subprocess
import sys
from dataclasses import asdict
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from src.common.image_io import load_image,save_json,save_image
from src.common.geometry import corners,apply_h
from src.common.evaluation import stats


def resolve_teacher(project_root: Path, explicit: Path | None = None) -> Path | None:
    """定位原版源码，显式选项优先于环境变量和相邻检出目录。"""
    configured = explicit or os.environ.get("PANORAMA_LAB002") or None
    candidate = Path(configured) if configured else project_root.parent / "Vision-Hu13" / "lab-002"
    candidate = candidate.expanduser().resolve()
    if (candidate / "python" / "panorama_stitch" / "__main__.py").is_file():
        return candidate
    if configured is not None:
        raise ValueError(f"无效的 LAB 002 目录：{candidate}。该目录应包含 python/panorama_stitch/。")
    return None


def original_cli(teacher:Path,out:Path,paths=()):
    out.mkdir(parents=True,exist_ok=True)
    args=[sys.executable,"-B","-m","panorama_stitch",*map(str,paths),"--output",str(out/"panorama.jpg"),
          "--debug-dir",str(out/"debug")]
    env=dict(os.environ,PYTHONPATH=str(teacher/"python"),PYTHONDONTWRITEBYTECODE="1",
             PYTHONIOENCODING="utf-8",OPENCV_FOR_THREADS_NUM="2")
    start=perf_counter()
    proc=subprocess.run(args,env=env,capture_output=True,encoding="utf-8")
    log=dict(argv=args,exit=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,wall_s=perf_counter()-start)
    save_json(out/"cli.json",log)
    return log


def observed_stitch(images, out, ids, pairs, timings, errors):
    """测量原函数调用，在 Python 进程内临时包裹入口，返回原结果对象。"""
    from panorama_stitch import pipeline
    stages={"extract_features":"feature_s","match_pair":"align_s","estimate_homography":"align_s",
            "compose_transforms":"align_s","warp_images":"warp_blend_s","blend_panorama":"warp_blend_s"}

    def observe(name):
        original=getattr(pipeline,name)
        @wraps(original)
        def measured(*args,**kwargs):
            start=perf_counter()
            try:
                result=original(*args,**kwargs)
            finally:
                timings[stages[name]]+=perf_counter()-start
            if name=="estimate_homography":
                a,b,m=args
                q=b.points[m.right_indices]
                residual=np.linalg.norm(apply_h(a.points[m.left_indices],result.transform)-q,axis=1)
                accepted=residual[result.inlier_mask]
                native=accepted*b.analysis_scale
                errors.extend(native)
                k=m.pair_index
                pairs.append(dict(left=ids[k]+1,right=ids[k+1]+1,kp_left=len(a.points),kp_right=len(b.points),
                    candidates=m.candidate_count,ratio_matches=m.ratio_match_count,mutual=m.mutual_match_count,
                    inliers=len(accepted),inlier_ratio=result.metrics.inlier_ratio,**stats(native),
                    raw_median_inlier_px=float(np.median(accepted)),raw_median_all_px=float(np.median(residual)),
                    analysis_scale=b.analysis_scale,status="ok"))
            return result
        return measured

    with ExitStack() as stack:
        for name in stages:
            stack.enter_context(patch.object(pipeline,name,observe(name)))
        return pipeline.stitch_images(images,debug_dir=out/"debug")


def baseline(obs,ids,out):
    from panorama_stitch.errors import StitchError
    from panorama_stitch.contracts import StitchOptions
    start=perf_counter()
    row=dict(method="baseline",model="teacher H",requested=len(ids),used=0,status="failed")
    pairs=[]
    errors=[]
    timings=dict(feature_s=0.,align_s=0.,warp_blend_s=0.)
    config=dict(options=asdict(StitchOptions()),quality="mobile",ordered_inputs=[obs.paths[i].name for i in ids],
                input_long_side=obs.side)
    try:
        if obs.side==0:
            fixed=0
            for i in ids:
                with Image.open(obs.paths[i]) as im:
                    w,h=im.size
                scale=min(1,1280/max(w,h))
                fixed+=3*w*h+3*round(w*scale)*round(h*scale)+1024**2
            if fixed>=384*1024**2:
                row.update(reason="适配入口预检：源图加分析图已超老师的 384 MiB 预算")
                row["wall_s"]=perf_counter()-start
                save_json(out/"run.json",dict(summary=row,pairs=pairs,parameters=config))
                return row,pairs
        images=[cv2.cvtColor(load_image(obs.paths[i],obs.side),cv2.COLOR_BGR2RGB) for i in ids]
        result=observed_stitch(images,out,ids,pairs,timings,errors)
        save_image(out/"panorama.jpg",cv2.cvtColor(result.image,cv2.COLOR_RGB2BGR))
        bad=[]
        for i,im,h in zip(ids,images,result.transforms):
            z=corners(im.shape)@h[2,:2]+h[2,2]
            if z.min()*z.max()<=0: bad.append(i+1)
        row.update(status="ok",used=len(ids),width=result.image.shape[1],height=result.image.shape[0],
            valid_fraction=1.,candidates=sum(r["candidates"] for r in pairs),mutual=sum(r["mutual"] for r in pairs),
            inliers=sum(r["inliers"] for r in pairs),pole_layers=bad,geometry_quality="pole_crossing" if bad else "no_pole_detected")
        row["inlier_ratio"]=row["inliers"]/row["mutual"]
        config.update(crop=asdict(result.crop),warnings=result.warnings,estimated_mib=result.estimated_working_set_mib,
                      exposure_gains=result.exposure_gains)
    except StitchError as exc:
        row["reason"]=str(exc)
    row.update(**timings,**stats(errors))
    row["wall_s"]=perf_counter()-start
    save_json(out/"run.json",dict(summary=row,pairs=pairs,parameters=config))
    return row,pairs

