"""所有数据集共用的完整切片推理、指标汇总和测试命令行。"""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.io import read_json, resolve_path, write_csv, write_json
from tools.metrics import paired_metrics, summarize
from tools.runtime import load_model, predict_batch


def _equal_means(rows, keys):
    """对已汇总单元等权，避免长患者或多实现重复增加权重。"""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, group in groups.items():
        values = {m: [r[m] for r in group if r[m] is not None]
            for m in ("psnr_db", "ssim", "rmse_hu", "hfen_pct")}
        result.append({**dict(zip(keys, key)), "units": len(group),
            **{m: float(np.mean(v)) if v else None for m, v in values.items()}})
    return result


def _image_metrics(patient, realization, state, z, dose, role, images, reference, window):
    """线程只算CPU指标；不把多个切片MSE池化后换算PSNR或RMSE。"""
    return [{"patient": patient, "realization": realization, "state": state, "z": int(z),
        "dose_fraction": dose, "dose_role": role, "kind": name,
        **paired_metrics(image, reference, *window)} for name, image in images.items()]


def predict_models(models, contexts, device, config, dataset, patient, realization, state, slices):
    return {name: predict_batch(model, contexts, device) for name, model in models.items()}


def summarize_results(rows, output):
    """逐实现、患者/剂量、剂量与总体依次等权，保留所有逐图数值。"""
    per_realization = summarize(rows, keys=("patient", "realization", "state", "dose_fraction", "dose_role", "kind"))
    per_patient_dose = _equal_means(per_realization, ("patient", "state", "dose_fraction", "dose_role", "kind"))
    per_dose = _equal_means(per_patient_dose, ("state", "dose_fraction", "dose_role", "kind"))
    overall = _equal_means(per_dose, ("kind",))
    by_role = _equal_means(per_dose, ("dose_role", "kind"))
    for filename, table in (("per_slice", rows), ("summary_by_realization", per_realization),
            ("summary_by_patient_dose", per_patient_dose), ("summary_by_dose", per_dose),
            ("summary_overall", overall), ("summary_by_dose_role", by_role)):
        write_csv(output/f"{filename}.csv", table)
    return {"overall": overall, "by_dose": per_dose, "by_dose_role": by_role,
        "patient_dose": per_patient_dose}


@torch.inference_mode()
def evaluate_dataset(config, manifest, dataset, resume=False):
    """只运行一个显式指定数据集；复用CTVolume、模型加载、预测和全图指标。"""
    from tools.evaluation_data import iter_volumes
    options = config["test"]
    output = resolve_path(config["output"])/dataset
    (output/"parts").mkdir(parents=True, exist_ok=True)
    device = options["device"]
    torch.set_num_threads(options["cpu_threads"])
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = {name: load_model(path, device)[0] for name, path in config["models"].items()}
    protocol = {"dataset": dataset, "models": {name: {"checkpoint": model.checkpoint_path,
        "step": model.checkpoint_step, "architecture": model.config.__dict__} for name, model in models.items()},
        "settings": options, "reference": "原始x；CQ为受控仿真参考，Mayo2020为官方ND配对参考",
        "aggregation": "逐图逐指标算术平均→实现等权→患者等权→剂量等权；不同数据集分开",
        "precision": "FP32，无AMP，无TF32；原生512×512，不裁边、不使用ROI",
        "ssim": "11窗口，高斯sigma1.5，总体协方差，完整reflect边界图均值",
        "hfen": "15×15 LoG sigma1.5，去离散直流，100×误差LoG范数/参考LoG范数",
        "source_manifest": manifest[dataset]}
    write_json(output/"settings.json", protocol)
    (output/"experiment_settings.txt").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    started = time.monotonic()
    rows, completed = [], []
    try:
        with ThreadPoolExecutor(max_workers=options["metric_workers"]) as executor:
            for volume, realization in iter_volumes(manifest, dataset):
                conditions = {int(c["id"]): c for c in volume.conditions}
                ids = volume.center_indices
                for state in manifest[dataset]["states"]:
                    part = output/"parts"/f"{volume.patient}_r{realization:02d}_s{state:02d}.json"
                    if resume and part.exists():
                        records = read_json(part)["rows"]
                        rows.extend(records)
                        completed.append(str(part))
                        print(f"复用完整结果：{part.name}", flush=True)
                        continue
                    condition = conditions[state]
                    dose = condition.get("dose_fraction")
                    role = condition.get("dose_role", "simulated_external" if dataset == "CQ500" else "official_ld")
                    records, pending = [], deque()
                    for start in range(0, len(ids), options["batch_size"]):
                        chosen = ids[start:start+options["batch_size"]]
                        contexts = np.stack([volume.context(z, state) for z in chosen])
                        predictions = predict_models(models, contexts, device, config, dataset,
                            volume.patient, realization, state, chosen)
                        for offset, z in enumerate(chosen):
                            images = {"input": volume.raw(z, state),
                                **{name: result[offset] for name, result in predictions.items()}}
                            pending.append(executor.submit(_image_metrics, volume.patient, realization,
                                state, z, dose, role, images, volume.reference(z), options["window_hu"]))
                            # 限制待算切片数量，同时让CPU指标与后续GPU前向重叠。
                            if len(pending) >= options["metric_workers"]*2:
                                records.extend(pending.popleft().result())
                        end = start+len(chosen)
                        if end % 64 == 0 or end == len(ids):
                            print(f"{dataset}/{volume.patient} 实现{realization} 剂量{state}："
                                f"{end}/{len(ids)}层，{len(models)}模型完成，累计{time.monotonic()-started:.1f}秒", flush=True)
                    for future in pending:
                        records.extend(future.result())
                    write_json(part, {"rows": records})
                    rows.extend(records)
                    completed.append(str(part))
                    write_json(output/"progress.json", {"completed_parts": completed,
                        "elapsed_seconds": time.monotonic()-started})
        summary = summarize_results(rows, output)
        write_json(output/"results.json", {**protocol, "completed": True,
            "elapsed_seconds": time.monotonic()-started, "metric_records": len(rows), **summary})
        for row in summary["overall"]:
            print(row, flush=True)
        return summary
    finally:
        models.clear()
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()


@torch.inference_mode()
def validate_patches(model, dataset, device, batch_size=1):
    """中心裁剪验证；保留旧MSE，并逐图计算PSNR后按非零状态、患者等权。"""
    was_training = model.training
    model.eval()
    groups = defaultdict(list)
    psnr_groups = defaultdict(list)
    for batch in DataLoader(dataset, batch_size=batch_size, num_workers=0):
        context = batch["context"].flatten(0, 1).to(device)
        predicted, _ = model(context)
        mse = (predicted.float()-batch["target"].to(device)).square().flatten(1).mean(1)
        for patient, state, error in zip(batch["patient"], batch["states"].flatten().tolist(), mse.tolist()):
            groups[patient, state].append(error)
            # 网络归一化范围为[-1,1]，data_range=2；等价于HU范围4096。
            psnr_groups[patient, state].append(10*float(np.log10(4/error)) if error > 0 else float("inf"))
    patients = defaultdict(list)
    patient_psnr = defaultdict(list)
    rows = []
    for (patient, state), values in groups.items():
        mean = float(np.mean(values))
        psnr = float(np.mean(psnr_groups[patient, state]))
        rows.append({"patient": patient, "state": state, "images": len(values), "mse": mean, "psnr_db": psnr})
        if state != 0:
            patients[patient].append(mean)
            patient_psnr[patient].append(psnr)
    model.train(was_training)
    return {"selection_mse": float(np.mean([np.mean(v) for v in patients.values()])),
            "selection_psnr_db": float(np.mean([np.mean(v) for v in patient_psnr.values()])),
            "protocol": {"crop": "沿用验证数据集的固定中心裁剪", "data_range_normalized": 2,
                "prediction_clipping": False, "states": "只将非零含噪状态用于选模",
                "aggregation": "逐图PSNR算术平均，再状态等权、患者等权"}, "groups": rows}
