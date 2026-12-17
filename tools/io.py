"""路径、JSON/CSV、HU转换与DICOM体积读写；不建立内容核验链。"""
from pathlib import Path
import csv
import json

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalize_hu(image):
    """网络固定使用[-1024,3072]→[-1,1]；磁盘HU不随之截断。"""
    return ((np.clip(image, -1024, 3072)-1024)/2048).astype(np.float32)


def denormalize_hu(image):
    return np.asarray(image, dtype=np.float32)*2048+1024


def dicom_headers(folder, series_uid=None):
    """只读成像技术标签，以物理层位置排序；多序列时要求明确选择。"""
    import pydicom
    tags = ["SeriesInstanceUID", "ImagePositionPatient", "ImageOrientationPatient",
            "PixelSpacing", "Rows", "Columns", "RescaleSlope", "RescaleIntercept"]
    records = []
    for path in sorted(Path(folder).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".dcm", ".dicom", ".ima", ""}:
            continue
        ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags)
        if series_uid is not None and str(ds.SeriesInstanceUID) != series_uid:
            continue
        records.append({"path": str(path), "series": str(ds.SeriesInstanceUID),
                        "position": list(map(float, ds.ImagePositionPatient)),
                        "orientation": list(map(float, ds.ImageOrientationPatient)),
                        "pixel_spacing_mm": list(map(float, ds.PixelSpacing))})
    if not records:
        raise ValueError(f"未找到CT切片：{folder}")
    if len({r["series"] for r in records}) != 1:
        raise ValueError("目录包含多个序列，请用series_uid选择需要的序列")
    orientation = np.asarray(records[0]["orientation"]).reshape(2, 3)
    normal = np.cross(*orientation)
    records.sort(key=lambda r: float(np.dot(r["position"], normal)))
    return records


def load_dicom_series(folder, series_uid=None):
    """逐层应用各自的斜率/截距，返回[Z,H,W]原始HU与几何。"""
    import pydicom
    records = dicom_headers(folder, series_uid)
    images = []
    for record in records:
        ds = pydicom.dcmread(record["path"])
        pixels = ds.pixel_array.astype(np.float64)
        images.append((pixels*float(ds.get("RescaleSlope", 1))+float(ds.get("RescaleIntercept", 0))).astype(np.float32))
    volume = np.stack(images)
    first = records[0]
    positions = np.asarray([r["position"] for r in records])
    normal = np.cross(*np.asarray(first["orientation"]).reshape(2, 3))
    spacing_z = float(np.median(np.diff(positions @ normal))) if len(positions) > 1 else None
    geometry = {"shape": list(volume.shape), "axis_order": "z,y,x",
                "pixel_spacing_mm": first["pixel_spacing_mm"], "orientation": first["orientation"],
                "positions_mm": positions.tolist(),
                "spacing_zyx_mm": [spacing_z, *first["pixel_spacing_mm"]]}
    return volume, geometry


def open_array(path, shape, resume=False):
    """生成端可显式续写；读取端直接np.load，不扫描整个数组。"""
    path = Path(path)
    shape = tuple(shape)
    if resume:
        array = np.load(path, mmap_mode="r+")
        if array.shape != tuple(shape) or array.dtype != np.float32:
            raise ValueError("续写数组的形状或类型与生成目标不匹配")
        return array
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)


def read_geometry(folder, root_meta=None, patient=None):
    """新缓存从patient.json取几何；旧缓存只取meta中的必要字段。"""
    folder = Path(folder)
    if (folder/"patient.json").exists():
        return read_json(folder/"patient.json")["geometry"]
    info = (root_meta or {})["patients"][str(patient)]
    return info.get("geometry", info)
