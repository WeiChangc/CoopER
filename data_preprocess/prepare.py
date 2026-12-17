"""通用DICOM→HU缓存入口；通过目录模板管理来源，不按数据集复制转换代码。"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tools.io import load_dicom_series, resolve_path, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--patients", nargs="+", required=True)
    parser.add_argument("--full-template", default="{patient}/full")
    parser.add_argument("--low-template", help="未提供时只转换参考卷，例如CQ500")
    parser.add_argument("--low-name", choices=("low", "quarter"), default="low")
    args = parser.parse_args()
    source, output = resolve_path(args.source_root), resolve_path(args.output_root)
    meta = {"format": "ct-hu-pairs", "patients": {}}
    for patient in args.patients:
        full, geometry = load_dicom_series(source/args.full_template.format(patient=patient))
        folder = output/patient
        folder.mkdir(parents=True, exist_ok=True)
        if args.low_template:
            low, low_geometry = load_dicom_series(source/args.low_template.format(patient=patient))
            if (low.shape != full.shape or not np.allclose(geometry["positions_mm"], low_geometry["positions_mm"], atol=0.01)
                    or not np.allclose(geometry["pixel_spacing_mm"], low_geometry["pixel_spacing_mm"])
                    or not np.allclose(geometry["orientation"], low_geometry["orientation"])):
                raise ValueError(f"{patient}的ND/LD不在相同采样网格，不能直接作为配对数据")
            np.save(folder/f"{args.low_name}_hu.npy", low)
        np.save(folder/"full_hu.npy", full)
        write_json(folder/"patient.json", {"geometry": geometry})
        meta["patients"][patient] = {"shape": list(full.shape), "geometry": geometry}
        print(f"已转换 {patient}：{full.shape}", flush=True)
    write_json(output/"meta.json", meta)


if __name__ == "__main__":
    main()
