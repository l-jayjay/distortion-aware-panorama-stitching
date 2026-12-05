"""宽视角全景拼接实验入口。所有相对默认路径按本文件解析。"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import sys

ROOT=Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "direction_01.json"
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/mpl"))
os.environ.setdefault("MPLBACKEND","Agg")
os.environ.setdefault("XDG_CACHE_HOME",str(ROOT/".cache"))
sys.dont_write_bytecode=True

import cv2
import numpy as np
import PIL

from src.common.features import Observations
from src.common.image_io import save_json,table
from src.common.metadata import metadata,sorted_photos
from src.direction_01.analysis import analyze
from src.direction_01.baseline import baseline, original_cli, resolve_teacher
from src.direction_01.focal_estimation import search
from src.direction_01.pipeline import run


def arguments():
    p=argparse.ArgumentParser(description="宽视角全景拼接实验")
    p.add_argument("--direction",type=int,choices=[1],default=1,help=argparse.SUPPRESS)
    p.add_argument("--mode",choices=["analyze","baseline","planar","cylindrical","focal-search","compare","failure-analysis","all"],default="all")
    p.add_argument("--input",type=Path,default=ROOT/"pic",help="JPG 目录，默认项目中的 pic/")
    p.add_argument("--teacher",type=Path,help="LAB 002 目录，原版对照才需要；也可设 PANORAMA_LAB002")
    p.add_argument("--config",type=Path,default=DEFAULT_CONFIG,help="JSON 参数，可覆盖默认配置")
    p.add_argument("--output",type=Path,default=ROOT/"results/direction_01",help="输出目录，默认项目中的 results/direction_01/")
    p.add_argument("--resolution",choices=["debug","standard","full"],default="debug")
    p.add_argument("--group",nargs="+",choices=list("ABCDE"))
    p.add_argument("--center",type=int,help="从 1 开始的中心照片编号，默认取序列中间")
    p.add_argument("--focal",type=float,help="工作分辨率的像素焦距")
    p.add_argument("--principal",nargs=2,type=float,metavar=("CX","CY"))
    p.add_argument("--feature",choices=["ORB","SIFT"])
    p.add_argument("--ratio",type=float)
    p.add_argument("--ransac",type=float,help="当前工作分辨率的阈值，px")
    p.add_argument("--model",choices=["translation","similarity"],default="similarity")
    return p.parse_args()


def reserve(folder):
    folder.mkdir(parents=True,exist_ok=True)
    try:
        (folder/"run.lock").touch(exist_ok=False)
    except FileExistsError:
        folder=folder/"runs"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        (folder/"run.lock").touch(exist_ok=False)
    return folder


def main():
    args=arguments()
    mode = args.mode
    config_path = args.config.expanduser().resolve()
    input_dir = args.input.expanduser().resolve()
    try:
        defaults = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        settings = json.loads(config_path.read_text(encoding="utf-8")) if config_path != DEFAULT_CONFIG else defaults
        cfg = {**defaults, **settings.get("config", settings)}
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise SystemExit(f"无法读取实验配置 {config_path}：{exc}") from exc
    for key in ("center","feature","ratio","ransac"):
        if getattr(args,key) is not None:
            cfg[key]=getattr(args,key)
    if not 0<cfg["ratio"]<1 or cfg["ransac"]<=0 or (args.focal is not None and args.focal<=0):
        raise SystemExit("请检查比率、阈值或焦距")
    with_baseline = mode in ("all", "baseline", "compare")
    teacher = None
    try:
        teacher = resolve_teacher(ROOT, args.teacher)
    except ValueError as exc:
        if with_baseline or args.teacher:
            raise SystemExit(str(exc)) from exc
    if with_baseline:
        if teacher is None:
            raise SystemExit("原版对照需要 LAB 002。请通过 --teacher 或 PANORAMA_LAB002 指定课程目录。")
        sys.path.insert(0, str(teacher / "python"))
    cv2.setNumThreads(2)
    cv2.setRNGSeed(cfg["seed"])
    if not input_dir.is_dir():
        raise SystemExit(f"照片目录不存在：{input_dir}。请将 JPG 放入 pic/ 或指定 --input。")
    paths = sorted_photos([
        metadata(p) for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
    ])
    files = [input_dir / row["file"] for row in paths]
    if len(files) < 2:
        raise SystemExit("至少需要两张 JPG 照片")
    if cfg["center"] is None:
        cfg["center"] = len(files) // 2 + 1
    if mode != "analyze" and not 1 <= cfg["center"] <= len(files):
        raise SystemExit("中心编号不在输入序列范围内")

    groups = {}
    if mode not in ("analyze", "focal-search"):
        for group in args.group or cfg["groups"]:
            count = cfg["groups"][group]
            start = cfg["center"] - 1 - count // 2
            if start < 0 or start + count > len(files):
                if args.group:
                    raise SystemExit(f"组 {group} 超出照片范围，请修改 --center 或 --group")
                continue
            groups[group] = list(range(start, start + count))
        if not groups:
            raise SystemExit("现有分组至少需要三张可围绕中心排列的照片，请检查输入或 --center。")

    target = args.output.expanduser().resolve()
    if target.is_relative_to(input_dir) or (teacher and target.is_relative_to(teacher)):
        raise SystemExit("输出目录必须与输入照片和老师源码隔离")
    out = reserve(target)
    print("输出",out,flush=True)
    side=cfg["resolutions"][args.resolution]
    if args.resolution!="debug":
        reference=paths[cfg["center"]-1] if 1<=cfg["center"]<=len(files) else paths[0]
        longest=max(reference["oriented_width"],reference["oriented_height"])
        debug_side=min(longest,cfg["resolutions"]["debug"] or longest)
        scale=min(longest,side or longest)/debug_side
        cfg["blend_width"]*=scale
        if args.ransac is None:
            cfg["ransac"]*=scale
    obs=Observations(files,side,cfg)
    save_json(out/"logs/config.json",dict(config=cfg,argv=sys.argv,python=sys.version,numpy=np.__version__,
        opencv=cv2.__version__,pillow=PIL.__version__,platform=platform.platform(),teacher=str(teacher) if teacher else None,input=str(input_dir)))
    if mode in ("all","analyze"):
        analyze(obs,paths,out)
    if mode=="analyze":
        return
    if groups:
        save_json(out/"data_analysis/groups.json", {
            group: [dict(index=i+1, file=files[i].name) for i in ids]
            for group, ids in groups.items()
        })
    if with_baseline:
        original_cli(teacher, out/"baseline/sample")
        if "A" in groups:
            original_cli(teacher, out/"baseline/original_jpg_A", [files[i] for i in groups["A"]])
    f=args.focal
    if mode in ("all","compare","cylindrical","focal-search","failure-analysis") and (f is None or mode=="focal-search"):
        f=search(obs,paths,out,args.principal)
    if mode=="focal-search":
        return
    from src.direction_01.figures import illustrations,comparison_figures,diagnose
    if f and mode in ("all","compare","cylindrical","failure-analysis"):
        illustrations(obs,cfg["center"]-1,f,args.principal,out,[i for ids in groups.values() for i in ids])
    summary,pairs=[],[]
    def record(group,method,obs,ids,res,f,model,center,folder=None):
        d=folder or out/method/res/group
        if method=="baseline":
            row,pr=baseline(obs,ids,d)
        else:
            row,pr=run(obs,ids,d,method,model,f,center)
        identity=dict(group=group,resolution=res,method=method,folder=d.relative_to(out).as_posix())
        summary.append(dict(**identity,**{k:v for k,v in row.items() if k!="method"}))
        pairs.extend([{**identity,**r} for r in pr])
        table(out/"metrics/experiment_summary.csv",summary)
        table(out/"metrics/pairwise_metrics.csv",pairs)
        save_json(out/"metrics/experiment_summary.json",dict(config=cfg,arguments=sys.argv,runs=summary))
        print(res,group,method,model,row["status"],row.get("reason",""),flush=True)
    comparison=mode in ("all","compare","failure-analysis")
    for group,ids in groups.items():
        if mode=="baseline" or (comparison and mode!="failure-analysis"):
            record(group,"baseline",obs,ids,args.resolution,f,"homography",args.principal)
        if mode=="planar" or comparison:
            record(group,"planar",obs,ids,args.resolution,f,"homography",args.principal)
        if mode in ("cylindrical","all","compare","failure-analysis"):
            if group==next(iter(groups)) and args.model!="translation":
                record(group,"cylindrical",obs,ids,args.resolution,f,"translation",args.principal,
                       out/"failure_cases"/"translation")
            record(group,"cylindrical",obs,ids,args.resolution,f,args.model,args.principal)
    if mode=="all" and args.resolution=="debug":
        g=cfg["standard_group"] if cfg["standard_group"] in groups else next(iter(groups))
        ids=groups[g]
        side2=cfg["resolutions"]["standard"]
        # 焦距、主点与几何内点阈值随工作图的实际高度等比例变化。
        hi=Observations(files,side2,cfg.copy())
        scale=hi.feature(ids[0]).shape[0]/obs.feature(ids[0]).shape[0]
        hi.cfg["ransac"]*=scale
        hi.cfg["blend_width"]*=scale
        center=None if args.principal is None else ((np.array(args.principal)+.5)*scale-.5).tolist()
        for method,model in [("baseline","homography"),("planar","homography"),("cylindrical",args.model)]:
            record(g,method,hi,ids,"standard",f*scale,model,center)
    if comparison:
        comparison_figures(obs,groups,summary,out,args.resolution)
        diagnose(summary,out,groups,obs)


if __name__=="__main__":
    main()

