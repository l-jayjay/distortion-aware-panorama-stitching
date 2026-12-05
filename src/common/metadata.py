#照片元数据提取与拍摄顺序整理模块
from pathlib import Path
from fractions import Fraction
import re

from PIL import Image

#需要提取的 EXIF 字段
TAGS = {274:"Orientation", 36867:"DateTimeOriginal", 37521:"SubSecTimeOriginal",
        271:"Make", 272:"Model", 42036:"LensModel", 37386:"FocalLength", 41989:"FocalLengthIn35mmFilm",
        34855:"ISO", 33437:"FNumber", 33434:"ExposureTime", 37377:"ShutterSpeedValue",
        37380:"ExposureBiasValue", 41988:"DigitalZoomRatio", 41486:"FocalPlaneXResolution",
        41487:"FocalPlaneYResolution", 41488:"FocalPlaneResolutionUnit", 36881:"OffsetTimeOriginal"}

#提取单张照片的信息
def metadata(path: Path) -> dict:
    with Image.open(path) as im:
        ex = im.getexif()
        values = {**dict(ex), **ex.get_ifd(34665)}
        w, h = im.size
        ow, oh = (h,w) if values.get(274) in (5,6,7,8) else (w,h)
        row = dict(file=path.name, bytes=path.stat().st_size, width=w, height=h,
                   oriented_width=ow, oriented_height=oh)
        row.update({name:str(values[tag]) if tag in values else None for tag,name in TAGS.items()})
        return row

#照片拍摄顺序整理
def sorted_photos(rows: list[dict]) -> list[dict]:
    def natural(row):
        return [int(s) if s.isdigit() else s.casefold() for s in re.split(r"(\d+)",row["file"])]
    ordered = sorted(rows, key=natural)
    # 若仅部分照片有时间，保留无时间照片的自然序位，由相邻匹配检验。
    dated = [r for r in ordered if r["DateTimeOriginal"]]
    def time_key(r):
        sub = r.get("SubSecTimeOriginal") or "0"
        return r["DateTimeOriginal"], Fraction("0."+sub) if sub.isdigit() else 0
    dated = iter(sorted(dated, key=time_key))
    return [next(dated) if r["DateTimeOriginal"] else r for r in ordered]

