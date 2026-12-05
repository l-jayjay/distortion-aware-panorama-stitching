import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from matplotlib import pyplot as plt

from src.common.image_io import load_image,read_rendered_image,save_image,save_json,table
from src.common.geometry import apply_h,corners
from src.common.projection import principal,cylindrical_image,cylindrical_points
from src.common.visualization import gallery,thumb,label,match_picture,aligned_preview


def read(path:Path):
    return json.loads(path.read_text(encoding="utf-8"))


def illustrations(obs,i,f,center,out,ids):
    d=out/"cylindrical"/"projection"
    im=load_image(obs.paths[i],obs.side)
    cyl,mask=cylindrical_image(im,f,center)
    save_image(d/"source_and_cylinder.jpg",gallery([("Source",im),("Cylinder",cyl)],2,(520,690)))
    save_image(d/f"frame_{i+1:02}.jpg",cyl)
    save_image(d/"valid.png",mask)
    for idx in sorted(set(ids)):
        source=load_image(obs.paths[idx],obs.side)
        warped,valid=cylindrical_image(source,f,center)
        save_image(d/"frames"/f"{idx+1:02}.jpg",warped)
        save_image(d/"masks"/f"{idx+1:02}.png",valid)
    grid=np.full((420,540,3),240,np.uint8)
    grid[::30,:]=35
    grid[:,::30]=35
    warped,valid=cylindrical_image(grid,300)
    save_image(d/"grid.jpg",gallery([("Input grid",grid),("Inverse sampling | f=300",warped),("Valid support",cv2.cvtColor(valid,cv2.COLOR_GRAY2BGR))],3,(390,340)))
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    deg=np.linspace(-78,78,321)
    a=np.deg2rad(deg)
    for ax,y1,y2,ylab in [(axes[0],np.tan(a),a,"x / f"),(axes[1],1/np.cos(a)**2,np.ones_like(a),"Horizontal scale / f (per rad)")]:
        ax.plot(deg,y1,label="Plane")
        ax.plot(deg,y2,label="Cylinder")
        ax.set(xlabel="Yaw (degrees)",ylabel=ylab)
        ax.legend()
        ax.grid(alpha=.25)
    fig.tight_layout()
    path=out/"comparisons/theory.png"
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150)
    plt.close(fig)


def edge_comparison(obs,group,paths,out):
    # 同一输入图像上的固定 ROI，映射到两个拼接结果中，不独立检索物体。
    geom={k:read(p/"geometry.json") for k,p in paths.items()}
    imgs={k:read_rendered_image(p/"panorama.jpg") for k,p in paths.items()}
    n=geom["planar"]["ids"][0]
    source=load_image(obs.paths[n-1],obs.side)
    h,w=source.shape[:2]
    roi=np.float64([[.20,.39],[.43,.39],[.43,.57],[.20,.57]])*[w,h]
    middle=len(geom["planar"]["ids"])//2
    anchor=np.asarray(geom["planar"]["matrices"][middle])
    cg=geom["cylindrical"]
    f=cg["focal"]
    ca=principal((h,w),cg["principal"])
    anchor_c=apply_h(ca[None,:],anchor)[0]
    def mapping(pts,k):
        if k=="cylindrical":
            return apply_h(cylindrical_points(pts,f,ca),np.array(cg["matrices"][0]))
        planar=apply_h(pts,np.array(geom["planar"]["matrices"][0]))
        return cylindrical_points(planar,f,anchor_c) if k=="fixed_H_cylinder" else planar
    # 固定所有 H、曝光、融合和源场景，仅对平面结果作锚点柱面重投影。
    repro,_=cylindrical_image(imgs["planar"],f,anchor_c)
    imgs["fixed_H_cylinder"]=repro
    panels=[]
    metrics=[]
    for k in ("planar","cylindrical","fixed_H_cylinder"):
        pts=mapping(roi,k)
        center=roi.mean(0)
        local=mapping(center+np.array([[-.5,0],[.5,0],[0,-.5],[0,.5]]),k)
        sx,sy=np.linalg.norm(local[1]-local[0]),np.linalg.norm(local[3]-local[2])
        x,y,ww,hh=cv2.boundingRect(pts.astype(np.float32))
        image=imgs[k]
        if x<0 or y<0 or x+ww>image.shape[1] or y+hh>image.shape[0]:
            return
        patch=image[y:y+hh,x:x+ww].copy()
        cv2.polylines(patch,[np.int32(pts-[x,y])],True,(0,200,255),2)
        panels.append((k,patch))
        metrics.append(dict(group=group,source_index=n,method=k,horizontal_step_px=sx,vertical_step_px=sy,
                            scale_ratio=sx/sy,roi_source=roi.tolist(),roi_output=pts.tolist()))
    dest=out/"comparisons"/f"edge_{group}"
    dest.mkdir(parents=True,exist_ok=True)
    annotated=source.copy()
    cv2.polylines(annotated,[roi.astype(np.int32)],True,(0,190,255),4)
    save_image(dest/"source_roi.jpg",thumb(annotated,800))
    # 所有图块共用同一显示比例，留白补齐；可直接比长度。
    tiled=np.full((max(im.shape[0] for _,im in panels)+40,sum(im.shape[1]+12 for _,im in panels),3),36,np.uint8)
    x=0
    for k,im in panels:
        tiled[32:32+im.shape[0],x:x+im.shape[1]]=im
        label(tiled,k,(x+2,23))
        x+=im.shape[1]+12
    save_image(dest/"same_scale.jpg",tiled)
    table(dest/"local_scales.csv",metrics)


def comparison_figures(obs,groups,rows,out,res):
    d=out/"comparisons"
    d.mkdir(parents=True,exist_ok=True)
    items=[]
    for g in groups:
        paths={}
        for method in ("baseline","planar","cylindrical"):
            matches=[r for r in rows if r["group"]==g and r["resolution"]==res and Path(r["folder"]).parts[0]==method]
            if not matches:
                continue
            r=matches[0]
            folder=out/r["folder"]
            im=None
            if r["status"]=="ok":
                im=thumb(read_rendered_image(folder/"panorama.jpg"),900)
                paths[method]=folder
            status="pole crossing" if r.get("pole_layers") else r["status"]
            items.append((f"{g}  {method}  {status}",im))
        if "planar" in paths and "cylindrical" in paths:
            edge_comparison(obs,g,{k:paths[k] for k in ("planar","cylindrical")},out)
    if items:
        save_image(d/"groups.jpg",gallery(items,3,(460,225)))
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for method in ("baseline","planar","cylindrical"):
        seq=[r for r in rows if Path(r["folder"]).parts[0]==method and r["resolution"]==res]
        for ax,var,ylab in zip(axes,["width","inlier_ratio"],["Output width (px)","Pooled pair inlier fraction"]):
            ax.plot([r["requested"] for r in seq],[r.get(var,np.nan) for r in seq],"o-",label=method)
            ax.set(xlabel="Number of inputs",ylabel=ylab)
            ax.legend()
    fig.tight_layout()
    fig.savefig(d/"metrics.png",dpi=145)
    plt.close(fig)


def diagnose(summary,out,groups,obs):
    d=out/"failure_cases"
    d.mkdir(parents=True,exist_ok=True)
    cases=[]
    for r in summary:
        if r["status"]=="ok":
            continue
        path=out/r["folder"]
        case=d/f"{r['method']}_{r['group']}_{r['resolution']}"
        case.mkdir(exist_ok=True)
        for p in [path/"run.json",path/"anchor.json",*path.glob("matches_*.jpg"),*path.glob("align_*.jpg")]:
            if p.is_file():
                shutil.copyfile(p,case/p.name)
        if (case/"anchor.json").is_file():
            data=read(case/"anchor.json")
            metrics=[]
            # 每张照片可有不同的校正尺寸，此处使用所属运行实际的形状。
            for idx,h,shape in zip(data["ids"],data["matrices"],data["shapes"]):
                h=np.asarray(h)
                c=corners(shape)
                z=c@h[2,:2]+h[2,2]
                metrics.append(dict(index=idx,z_min=z.min(),z_max=z.max(),crosses=int(z.min()*z.max()<=0)))
            table(case/"denominators.csv",metrics)
            failed_layers=[entry["index"] for entry in metrics if entry["crosses"]]
            if failed_layers and r["method"]=="planar":
                # 在实际跨极点的第一层取相邻对，检验局部对应仍然成立。
                pos=min(data["ids"].index(failed_layers[0]),len(data["ids"])-2)
                i,j=data["ids"][pos]-1,data["ids"][pos+1]-1
                p,q,counts,_=obs.match(i,j)
                h=np.asarray(read(path/"run.json")["adjacent"][pos])
                residual=np.linalg.norm(apply_h(p,h)-q,axis=1)
                within=residual<=obs.cfg["ransac"]
                a,b=(load_image(obs.paths[idx],obs.side) for idx in (i,j))
                stem=f"boundary_{i+1:02}-{j+1:02}"
                save_image(case/(stem+"_matches.jpg"),match_picture(a,b,p,q,within))
                save_image(case/(stem+"_align.jpg"),aligned_preview(a,b,h))
                save_json(case/(stem+".json"),dict(**counts,left=i+1,right=j+1,
                    within_threshold=int(within.sum()),threshold_px=obs.cfg["ransac"],
                    median_all_px=float(np.median(residual))))

            fig,ax=plt.subplots(figsize=(6,3))
            ax.vlines([m["index"] for m in metrics],[m["z_min"] for m in metrics],[m["z_max"] for m in metrics],lw=4)
            ax.axhline(0,color="red",ls="--")
            ax.set(xlabel="Ordered image index",ylabel="Corner denominator range")
            fig.tight_layout()
            fig.savefig(case/"pole_diagnostic.png",dpi=145)
            plt.close(fig)
        save_json(case/"inputs.json",dict(ordered_inputs=[dict(index=i+1,file=obs.paths[i].name) for i in groups[r["group"]]],
            parameters=read(out/"logs/config.json"), focal=r.get("f_px"),model=r.get("model")))
        corrected=next((s for s in summary if s["group"]==r["group"] and s["resolution"]==r["resolution"]
                        and s["method"]=="cylindrical" and s["status"]=="ok"),None)
        if corrected:
            other=out/corrected["folder"]
            preview=next(other.glob("align_*.jpg"),None)
            before=next(path.glob("align_*.jpg"),None)
            if before and preview:
                save_image(case/"alignment_comparison.jpg",gallery([
                    (r["model"],read_rendered_image(before)),(corrected["model"],read_rendered_image(preview))],2,(515,610)))
        cases.append(dict(group=r["group"],resolution=r["resolution"],folder=r["folder"],reason=r["reason"],
            compared_runs=[s["folder"] for s in summary if s["group"]==r["group"] and s["resolution"]==r["resolution"] and s["status"]=="ok"]))
    save_json(d/"cases.json",cases)

