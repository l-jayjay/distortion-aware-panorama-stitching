from pathlib import Path
import hashlib
from PIL import Image
import cv2
import numpy as np

from src.common.geometry import GeometryError,fit,pair_problem
from src.common.image_io import load_image,save_image,table
from src.common.visualization import gallery,match_picture,aligned_preview,thumb
from src.common.evaluation import stats,grid_count,overlap


def analyze(obs, rows, out: Path):
    d=out/"data_analysis"
    table(d/"image_metadata.csv",rows)
    integrity=[]
    for path in obs.paths:
        with Image.open(path) as image:
            image.load()
        integrity.append(dict(file=path.name,full_decode="OK",sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    table(d/"input_integrity.csv",integrity)
    items=[(f"{i+1:02}",load_image(p,220)) for i,p in enumerate(obs.paths)]
    save_image(d/"contact_sheet.jpg",gallery(items,6,(165,248)))
    measurements=[]
    for i in range(len(rows)):
        j=(i+1)%len(rows)
        a,b=obs.feature(i),obs.feature(j)
        p,q,counts,_=obs.match(i,j)
        row=dict(left=i+1,right=j+1,left_file=obs.paths[i].name,right_file=obs.paths[j].name,**counts)
        ok=np.zeros(len(p),bool)
        h=None
        try:
            h,ok,e=fit(p,q,"homography",obs.cfg["ransac"],obs.cfg["seed"])
            row.update(inliers=int(ok.sum()),inlier_ratio=float(ok.mean()),**stats(e[ok]),
                       left_cells_4x4=grid_count(p[ok],a.shape),right_cells_4x4=grid_count(q[ok],b.shape),
                       median_dx=float(np.median((q-p)[ok,0])) if ok.any() else None)
            reason = pair_problem(ok, e, obs.cfg)
            if reason:
                row.update(status="failed", reason=reason)
            else:
                row.update(overlap_target=overlap(h,a.shape,b.shape),status="ok")
        except GeometryError as exc:
            row.update(status="failed",reason=str(exc))
        if i in {0,len(rows)//2,len(rows)-1} or row["status"]=="failed":
            left,right=(load_image(obs.paths[k],obs.side) for k in (i,j))
            prefix=f"{i+1:02}-{j+1:02}"
            save_image(d/f"matches_{prefix}.jpg",match_picture(left,right,p,q,ok))
            if h is not None:
                save_image(d/f"align_{prefix}.jpg",aligned_preview(left,right,h))
            for point in a.pts:
                cv2.circle(left,tuple(point.astype(int)),2,(40,200,255),1)
            save_image(d/f"features_{i+1:02}.jpg",thumb(left,800))
        measurements.append(row)
    table(d/"pairwise_matches.csv",measurements)
    table(d/"image_order.csv",[dict(index=i+1,file=r["file"],DateTimeOriginal=r["DateTimeOriginal"],
        SubSecTimeOriginal=r["SubSecTimeOriginal"],order_basis="EXIF + natural tie-break" if r["DateTimeOriginal"] else "natural filename; inspect adjacent matches",
        next_pair=measurements[i]["status"]) for i,r in enumerate(rows)])

