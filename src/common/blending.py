"""每次仅映射单张输入到其局部外接框，全景只常驻颜色累加和权重。"""
import cv2
import numpy as np
from .geometry import corners,apply_h,GeometryError


def blend(layers,size,transforms,width):
    w,h=size
    rgb=np.zeros((h,w,3),np.float32)
    weights=np.zeros((h,w),np.float32)
    for (im,mask),matrix in zip(layers,transforms):
        points=apply_h(corners(im.shape),matrix)
        x,y=np.maximum(0,np.floor(points.min(0)).astype(int))
        r,b=np.minimum([w,h],np.ceil(points.max(0)).astype(int)+1)
        local=np.array([[1.,0,-x],[0,1,-y],[0,0,1]])@matrix
        roi=(int(r-x),int(b-y))
        image=cv2.warpPerspective(im,local,roi,flags=cv2.INTER_LINEAR)
        # 只有双线性采样的所有邻域都有效才使用该像素。
        valid=cv2.warpPerspective(mask,local,roi,flags=cv2.INTER_LINEAR)==255
        pad=np.pad(valid.astype(np.uint8),1)
        weight=np.minimum(cv2.distanceTransform(pad,cv2.DIST_L2,3)[1:-1,1:-1]/width,1)
        rgb[y:b,x:r]+=image*weight[:,:,None]
        weights[y:b,x:r]+=weight
    valid=(weights>0).astype(np.uint8)*255
    x,y,w,h=cv2.boundingRect(valid)
    if not w or not h:
        raise GeometryError("累计掩膜无有效像素")
    # 分行归一化，避免另建全画布浮点副本。
    image=np.zeros((h,w,3),np.uint8)
    for j in range(0,h,256):
        area=np.s_[y+j:y+min(h,j+256),x:x+w]
        image[j:j+256]=np.clip(rgb[area]/np.maximum(weights[area],1e-9)[:,:,None],0,255)
    shift=np.array([[1,0,-x],[0,1,-y],[0,0,1]])
    return image,valid[y:y+h,x:x+w],[shift@t for t in transforms]

