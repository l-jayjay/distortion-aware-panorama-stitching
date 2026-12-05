from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.common.metadata import metadata, sorted_photos
from src.common.image_io import load_image
from src.common.projection import cylindrical_points,inverse_points,cylindrical_image,scaled_focal,principal
from src.common.geometry import fit,apply_h,canvas,GeometryError
from src.common.blending import blend


def test_sequence():
    def row(name,date=None,sub=None):
        return dict(file=name,DateTimeOriginal=date,SubSecTimeOriginal=sub)
    assert [r["file"] for r in sorted_photos([row("f10"),row("f2")])]==["f2","f10"]
    items=[row("f3","2024:01:02","2"),row("f9","2024:01:01"),row("f10","2024:01:02","12")]
    assert [r["file"] for r in sorted_photos(items)]==["f9","f10","f3"]


def test_exif(tmp_path):
    data=np.zeros((12,20,3),np.uint8)
    data[:6,:10,0]=255
    ex=Image.Exif()
    ex[274]=6
    path=tmp_path/"测试—图.png"
    Image.fromarray(data).save(path,exif=ex)
    m=metadata(path)
    assert (m["oriented_width"],m["oriented_height"])==(12,20)
    assert np.array_equal(load_image(path)[:,:,::-1],np.rot90(data,-1))


@pytest.mark.parametrize("f",[110.,540.,1820.])
def test_cylinder_roundtrip_and_scale(f):
    center=np.array([312.25,400.75])
    p=np.array([[0.,0.],[31.,44.],center,[600.,700.]])
    c=cylindrical_points(p,f,center)
    np.testing.assert_allclose(inverse_points(c,f,center),p,atol=1e-10)
    np.testing.assert_allclose(cylindrical_points(p/2,scaled_focal(f,.5),center/2),c/2)
    assert np.isnan(inverse_points(np.array([[center[0]+2*f,center[1]]]),f,center)).all()


def test_actual_sampler_and_black_mask():
    grid=np.zeros((51,81,3),np.uint8)
    grid[:,:,0]=np.arange(81)
    grid[:,:,1]=np.arange(51)[:,None]
    im,mask=cylindrical_image(grid,45)
    pts=np.float64([[25,17],[40,25],[55,36]])
    uv=inverse_points(pts,45,principal(grid.shape))
    for (x,y),expect in zip(pts.astype(int),uv):
        assert mask[y,x]==255
        np.testing.assert_allclose(im[y,x,:2],expect,atol=.56)
    black,mask=cylindrical_image(np.zeros_like(grid),45)
    assert mask[25,40]==255 and mask[0,0]==0 and not black.any()


def test_transform_direction():
    from src.common.geometry import compose_transforms
    p=np.array([[10,20],[40,25],[30,50],[10,72],[50,90]],dtype=float)
    hs=[]
    for shift in ([8,-2],[12,3]):
        h,mask,_=fit(p,p+shift,"translation",1,1)
        np.testing.assert_allclose(apply_h(p,h),p+shift)
        hs.append(h)
    left,mid,right=compose_transforms(hs)
    np.testing.assert_allclose(apply_h(p,left),p+[8,-2])
    np.testing.assert_allclose(apply_h(p,mid),p)
    np.testing.assert_allclose(apply_h(p,right),p-[12,3])


def test_canvas_and_mask_union():
    cfg=dict(max_side=400,max_pixels=12000,max_span=12)
    identity=np.eye(3)
    size,ts=canvas([(20,40)],[identity],cfg)
    assert size==(40,20)
    im=np.zeros((20,40,3),np.uint8)
    mask=np.zeros((20,40),np.uint8)
    mask[2:-2,2:-2]=255
    out,valid,_=blend([(im,mask)],size,ts,25)
    assert out.shape==(16,36,3) and np.all(valid)
    pole=identity.copy()
    pole[2,0]=-.05
    with pytest.raises(GeometryError,match="跨零"):
        canvas([(20,40)],[pole],cfg)
    with pytest.raises(GeometryError,match="预算"):
        canvas([(150,150)],[identity],cfg)



def test_teacher_observation_preserves_pixels(tmp_path, teacher_source):
    from panorama_stitch.pipeline import stitch_images
    from src.direction_01.baseline import observed_stitch
    rng=np.random.default_rng(41)
    image=rng.integers(0,256,(210,480,3),np.uint8)
    frames=[image[:,:330].copy(),image[:,130:].copy()]
    reference=stitch_images(frames)
    pairs,errors=[],[]
    measured=observed_stitch(frames,tmp_path,[0,1],pairs,dict(feature_s=0.,align_s=0.,warp_blend_s=0.),errors)
    np.testing.assert_array_equal(measured.image,reference.image)
    assert pairs[0]["inliers"]==reference.match_metrics[0].inlier_count==len(errors)


def test_intrinsics_across_resolutions():
    from src.direction_01.focal_estimation import camera_estimate
    base = camera_estimate((480, 640), 600.)
    for scale in (1, 2, 4):
        shape = (480 * scale, 640 * scale)
        f = 600. * scale
        result = camera_estimate(shape, f)
        np.testing.assert_allclose(result["K"], [
            [f, 0, (shape[1] - 1) / 2], [0, f, (shape[0] - 1) / 2], [0, 0, 1]])
        assert result["theoretical_hfov_deg"] == pytest.approx(base["theoretical_hfov_deg"])
        assert result["theoretical_vfov_deg"] == pytest.approx(base["theoretical_vfov_deg"])


def test_focal_prior_uses_consistent_exif_or_assumed_view():
    from src.direction_01.focal_estimation import focal_prior

    def prior(values):
        metadata = [{"FocalLengthIn35mmFilm": value} for value in values]
        return focal_prior((480, 640), metadata, {"assumed_hfov": 90})

    focal, source = prior(["48", "48"])
    assert focal == pytest.approx(48 * 800 / np.hypot(36, 24))
    assert source.startswith("JPG EXIF")
    for values in ([None, None], [None, "48"], ["48", "28"]):
        focal, source = prior(values)
        assert focal == pytest.approx(320.)
        assert source == "assumed horizontal FOV"
