"""导出论文用 L506 等距切片及统一条件下的推理开销。"""
import argparse
import gc
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.evaluation import predict_models
from tools.io import read_json, resolve_path, write_csv, write_json
from tools.evaluation_data import iter_volumes
from tools.runtime import load_model


def write_images(folder, center, hu, window):
    """分别保存原生浮点 HU 与用于选区的腹窗灰度图。"""
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder/f"z{center:04d}"
    array = np.asarray(hu, dtype=np.float32)
    np.save(stem.with_suffix(".npy"), array)
    lo, hi = window
    gray = np.rint((np.clip(array, lo, hi)-lo)*(255/(hi-lo))).astype(np.uint8)
    Image.fromarray(gray).save(stem.with_suffix(".png"), compress_level=1)


def dose_directory(dose):
    return f"dose_{dose['state']:02d}"


def sample_centers(centers, count):
    return [int(centers[index]) for index in np.rint(np.linspace(0, len(centers)-1, count)).astype(int)]


def model_sources(config):
    """以原正式评估配置定位检查点与病例，复用每图随机路由设置。"""
    entries = []
    for method in config["models"]:
        evaluation = read_json(resolve_path(f"configs/evaluation/{method['evaluation']}.json"))
        root = resolve_path(evaluation["output"])/"L506"
        result = read_json(root/"results.json")
        recorded = result["models"][method["result_name"]]
        checkpoint = resolve_path(evaluation["models"][method["result_name"]]).resolve()
        if not result["completed"] or Path(recorded["checkpoint"]).resolve() != checkpoint:
            raise ValueError(f"{method['name']} 的正式评估与当前配置不一致")
        entries.append({**method, "evaluation_config": evaluation, "stats_dir": str(root),
                        "checkpoint": str(checkpoint), "step": recorded["step"]})
    return entries


def measure(model, model_id, volume, realization, doses, centers, evaluation, warmup):
    """用现有评估前向与随机流；以同步 CUDA event 计单次模型前向。"""
    before = torch.cuda.Event(enable_timing=True)
    after = torch.cuda.Event(enable_timing=True)
    axes = [(dose["state"], z) for dose in doses for z in centers]
    contexts = [volume.context(z, state)[None] for state, z in axes]
    # 模型前后钩子排除读盘、传输、PNG编码与评分。
    with model.register_forward_pre_hook(lambda *unused: before.record()), \
            model.register_forward_hook(lambda *unused: after.record()):
        measurements = []
        for index in range(-warmup, len(axes)):
            sample = index % len(axes)
            state, z = axes[sample]
            predict_models({model_id: model}, contexts[sample], "cuda", evaluation, "L506",
                           volume.patient, realization, state, [z])
            after.synchronize()
            if index >= 0:
                measurements.append({"state": state, "z": z, "ms": before.elapsed_time(after)})
    return measurements


@torch.inference_mode()
def export(config):
    output = resolve_path(config["output"])
    images = output/"images"
    entries = model_sources(config)
    manifest = read_json(resolve_path(entries[0]["evaluation_config"]["manifest"]))
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for volume, realization in iter_volumes(manifest, "L506"):
        positions = sample_centers(volume.center_indices, config["centers"])
        doses = [{"state": int(item["id"]), "fraction": item["dose_fraction"], "role": item["dose_role"]}
                 for item in volume.conditions if item["id"] in manifest["L506"]["states"]]
        write_json(output/"settings.json", {"dataset": "L506", "realization": realization,
                   "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
                   "prediction_dtype": "float32 HU", "sizes": [512, 512], "centers": positions, "doses": doses,
                   "display_window_hu": config["display_window_hu"], "timing_warmup": config["timing_warmup"],
                   "timing_positions_per_dose": config["timing_positions_per_dose"], "models": entries})
        for center in positions:
            write_images(images/"reference", center, volume.reference(center), config["display_window_hu"])
        for dose in doses:
            for center in positions:
                write_images(images/"input"/dose_directory(dose), center, volume.raw(center, dose["state"]),
                             config["display_window_hu"])
        print(f"保存了 {len(positions)} 层的参考图和全部含噪输入", flush=True)
        benchmark_centers = sample_centers(positions, config["timing_positions_per_dose"])
        for entry in entries:
            model_id = entry["id"]
            model, _ = load_model(entry["checkpoint"], "cuda")
            if model.checkpoint_step != entry["step"]:
                raise ValueError(f"{entry['name']} 的检查点步数发生变化")
            timing = measure(model, model_id, volume, realization, doses, benchmark_centers,
                             entry["evaluation_config"], config["timing_warmup"])
            times = [row["ms"] for row in timing]
            timing_row = {"id": model_id, "step": model.checkpoint_step,
                          "parameters": sum(p.numel() for p in model.parameters()), "n": len(times),
                          "latency_mean_ms": float(np.mean(times)), "latency_p50_ms": float(np.median(times)),
                          "latency_p95_ms": float(np.percentile(times, 95))}
            write_json(output/"timing"/f"{model_id}.json", timing_row)
            write_csv(output/"timing"/f"{model_id}_samples.csv", timing)
            print(entry["name"], timing_row, flush=True)
            for dose in doses:
                folder = images/model_id/dose_directory(dose)
                for center in positions:
                    # 中断后只复用已成对落盘的帧。
                    stem = folder/f"z{center:04d}"
                    if stem.with_suffix(".npy").exists() and stem.with_suffix(".png").exists():
                        continue
                    prediction = predict_models(
                        {model_id: model}, volume.context(center, dose["state"])[None], "cuda",
                        entry["evaluation_config"], "L506", volume.patient, realization, dose["state"], [center],
                    )[model_id][0]
                    if not np.isfinite(prediction).all():
                        raise FloatingPointError(f"{model_id} {dose['state']} z={center} 输出包含非有限数")
                    write_images(folder, center, prediction, config["display_window_hu"])
                print(f"{entry['name']} 剂量 {dose['fraction']:.3%} 完成 {len(positions)} 层", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        write_json(output/"completed.json", {"models": len(entries), "dose_count": len(doses),
                                            "positions": len(positions), "predictions": len(entries)*len(doses)*len(positions)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/evaluation/model_entries.json")
    args = parser.parse_args()
    export(read_json(resolve_path(args.config)))


if __name__ == "__main__":
    main()
