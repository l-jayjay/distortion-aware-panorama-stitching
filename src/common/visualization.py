from pathlib import Path
import cv2
import numpy as np

from .image_io import save_image


def thumb(im: np.ndarray, side: int) -> np.ndarray:
    scale = min(1,side/max(im.shape[:2]))
    return cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)


def label(im, text, position=(8,23)):
    cv2.putText(im,text,position,cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(im,text,position,cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),1,cv2.LINE_AA)


def gallery(items, cols: int, cell=(280,210)) -> np.ndarray:
    w,h = cell
    out = np.full((((len(items)+cols-1)//cols)*h,cols*w,3),36,np.uint8)
    for idx,(caption,im) in enumerate(items):
        x,y = (idx%cols)*w,(idx//cols)*h
        if im is not None:
            scale=min(w/im.shape[1],(h-28)/im.shape[0])
            tile=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            out[y:y+tile.shape[0],x:x+tile.shape[1]]=tile
        label(out,caption,(x+5,y+h-8))
    return out


def match_picture(a,b,p,q,inliers):
    sa,sb = thumb(a,600),thumb(b,600)
    out = np.zeros((max(sa.shape[0],sb.shape[0]),sa.shape[1]+sb.shape[1],3),np.uint8)
    out[:sa.shape[0],:sa.shape[1]]=sa
    out[:sb.shape[0],sa.shape[1]:]=sb
    for idx in np.linspace(0,len(p)-1,min(len(p),90),dtype=int):
        start=np.rint(p[idx]*sa.shape[0]/a.shape[0]).astype(int)
        end=np.rint(q[idx]*sb.shape[0]/b.shape[0]).astype(int)+[sa.shape[1],0]
        cv2.line(out,tuple(start),tuple(end),(80,230,100) if inliers[idx] else (30,70,245),1,cv2.LINE_AA)
    return out


def aligned_preview(a,b,h,ma=None,mb=None):
    # 红通道来自参考图，蓝绿来自左图，错位呈彩色分边。
    size=(b.shape[1],b.shape[0])
    left=cv2.warpPerspective(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),h,size)
    right=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    return thumb(cv2.merge((left,left,right)),800)

