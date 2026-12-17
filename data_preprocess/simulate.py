"""Mayo/CQ500等CT的统一剂量生成入口；物理参数、目录模板均由argparse/JSON指定。"""
from dataclasses import asdict
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tools.io import load_dicom_series, open_array, read_geometry, read_json, resolve_path, write_json
from tools.projection import AstraProjector, ProjectionGeometry, simulate_slice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--source-root")
    parser.add_argument("--output-root")
    parser.add_argument("--patients", nargs="+")
    parser.add_argument("--source-format", choices=("dicom", "array"))
    parser.add_argument("--source-template")
    parser.add_argument("--reference-file")
    parser.add_argument("--input-base", choices=("x", "r"))
    parser.add_argument("--doses", nargs="+", type=float)
    parser.add_argument("--i0", type=float)
    parser.add_argument("--electronic-variance", type=float)
    parser.add_argument("--count-floor", type=float)
    parser.add_argument("--mu-water", type=float)
    parser.add_argument("--projection-hu-clip", nargs=2, type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpu-index", type=int)
    parser.add_argument("--angles", type=int)
    parser.add_argument("--detector-count", type=int)
    parser.add_argument("--detector-spacing-mm", type=float)
    parser.add_argument("--source-detector-distance-mm", type=float)
    parser.add_argument("--object-detector-distance-mm", type=float)
    parser.add_argument("--filter-type")
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    options = {"source_format": "array", "source_template": "{patient}",
               "reference_file": "full_hu.npy", "input_base": "x", "i0": 150000.0,
               "electronic_variance": 10.0, "count_floor": 1.0, "mu_water": 0.0192,
               "projection_hu_clip": [-1000, 3072], "seed": 3407, "gpu_index": 0,
               "angles": 1152, "detector_count": 672, "detector_spacing_mm": 1.85,
               "source_detector_distance_mm": 1361.2, "object_detector_distance_mm": 615.18,
               "filter_type": "ram-lak", "save_every": 16}
    if args.config:
        options.update(read_json(resolve_path(args.config)))
    options.update({k: v for k, v in vars(args).items() if v is not None and k not in {"config", "resume"}})
    source, output = resolve_path(options["source_root"]), resolve_path(options["output_root"])
    doses = options["doses"]
    conditions = [{"id": 0, "name": "ndct", "file": "reference_hu.npy", "dose_fraction": None}]+[
        {"id": i+1, "name": f"dose_{d:.6g}", "file": f"dose_{i+1:02d}_hu.npy", "dose_fraction": d}
        for i, d in enumerate(doses)]
    for condition, role in zip(conditions, options.get("dose_roles", [])):
        condition["dose_role"] = role
    output.mkdir(parents=True, exist_ok=True)
    meta = read_json(output/"meta.json") if args.resume and (output/"meta.json").exists() else {"patients": {}}
    meta.update(format="ct-simulation", stored_base=options["input_base"], conditions=conditions, generation=options)
    for patient in options["patients"]:
        source_folder = source/options["source_template"].format(patient=patient)
        if options["source_format"] == "dicom":
            full, info = load_dicom_series(source_folder)
        else:
            full = np.load(source_folder/options["reference_file"], mmap_mode="r")
            source_meta = read_json(source/"meta.json") if (source/"meta.json").exists() else None
            info = read_geometry(source_folder, source_meta, patient)
        spacing = info.get("pixel_spacing_mm", info.get("spacing_zyx_mm", [None]*3)[1:])
        geometry = ProjectionGeometry.from_image(full.shape[-2:], spacing, **{key: options[key] for key in
            ("angles", "detector_count", "detector_spacing_mm", "source_detector_distance_mm",
             "object_detector_distance_mm", "filter_type")})
        folder = output/patient
        folder.mkdir(exist_ok=True)
        fbp_folder = resolve_path(options.get("fbp_output_root", output)) / patient
        fbp_folder.mkdir(parents=True, exist_ok=True)
        paths = [folder/c["file"] for c in conditions]+[fbp_folder/"fbp_reference_hu.npy"]
        # 续跑时已完成患者可复用，尚未开始的患者仍应正常创建数组。
        arrays = [open_array(path, full.shape, args.resume and path.exists()) for path in paths]
        progress_path = folder/"progress.json"
        start = read_json(progress_path)["completed_slices"] if args.resume and progress_path.exists() else 0
        with AstraProjector(geometry, options["gpu_index"]) as projector:
            for z in range(start, len(full)):
                x = np.asarray(full[z])
                r, images, floors = simulate_slice(x, doses, projector, patient, z, **{key: options[key] for key in
                    ("seed", "i0", "electronic_variance", "count_floor", "mu_water", "projection_hu_clip", "input_base")})
                arrays[0][z], arrays[-1][z] = x, r
                for array, image in zip(arrays[1:-1], images):
                    array[z] = image
                if (z+1) % options["save_every"] == 0 or z+1 == len(full):
                    for array in arrays:
                        array.flush()
                    write_json(progress_path, {"completed_slices": z+1})
                    print(f"{patient}：{z+1}/{len(full)}，当前各剂量计数截底比例{floors}", flush=True)
        for array in arrays:
            array._mmap.close()
        write_json(folder/"patient.json", {"geometry": info, "projection": asdict(geometry)})
        meta["patients"][patient] = {"shape": list(full.shape), "geometry": info}
        write_json(output/"meta.json", meta)


if __name__ == "__main__":
    main()
