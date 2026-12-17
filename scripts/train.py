"""集中训练入口；PowerShell一行启动，可顺序执行多份独立配置。"""
from pathlib import Path
import argparse
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader
from src.loss import CollaborationLoss
from tools.evaluation import validate_patches
from tools.io import read_json, resolve_path, write_json
from tools.runtime import build_model, make_dataset, save_checkpoint, seed_everything
from tools.training import EpochBatchSampler, backward_batch, cosine_learning_rate, resolve_training_steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, nargs="+", help="单份或多份配置；按给定顺序独立训练")
    parser.add_argument("--output", required=True, help="多组训练按配置中的ablation名称写入独立子目录")
    start_group = parser.add_mutually_exclusive_group()
    start_group.add_argument("--resume")
    start_group.add_argument("--initialize")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stop-after", type=int, help="只运行本次指定步数并保存，不改变总余弦周期")
    parser.add_argument("--print-config", action="store_true")
    overrides = {
        "steps": ("training", "steps", int), "epochs": ("training", "epochs", int),
        "batch-size": ("training", "batch_size", int),
        "lr": ("training", "learning_rate", float), "weight-decay": ("training", "weight_decay", float),
        "min-lr": ("training", "minimum_learning_rate", float),
        "gradient-clip": ("training", "gradient_clip", float), "validate-every": ("training", "validate_every", int),
        "validation-batch-size": ("training", "validation_batch_size", int), "log-every": ("training", "log_every", int),
        "crop-size": ("data", "crop_size", int), "views": ("data", "views", int),
        "sampling": ("data", "sampling", str), "position-sampling": ("data", "position_sampling", str),
        "base-channels": ("architecture", "base_channels", int),
        "stem-kind": ("architecture", "stem_kind", str), "stem-width": ("architecture", "stem_width", int),
        "stem-stat-window": ("architecture", "stem_stat_window", int), "stem-stat-scale": ("architecture", "stem_stat_scale", float),
        "gate-beta": ("architecture", "gate_beta", float), "degradation-channels": ("architecture", "degradation_channels", int),
        "selection-metric": ("training", "selection_metric", str),
        "expansion": ("architecture", "expansion", float),
        "consistency-weight": ("loss", "consistency", float), "structure-weight": ("loss", "structure", float),
        "consistency-mode": ("loss", "mode", str), "bt-lambda": ("loss", "bt_lambda", float),
        "eps": ("loss", "eps", float), "min-samples": ("loss", "min_samples", int),
        "warmup-steps": ("loss", "warmup_steps", int), "ramp-steps": ("loss", "ramp_steps", int)}
    budget_group = parser.add_mutually_exclusive_group()
    for name, (_, _, kind) in overrides.items():
        group = budget_group if name in {"steps", "epochs"} else parser
        group.add_argument("--"+name, type=kind)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--states", nargs="+", type=int)
    parser.add_argument("--consistency-levels", nargs=3, type=float)
    parser.add_argument("--structure-levels", nargs=3, type=float)
    parser.add_argument("--heads", nargs=4, type=int)
    parser.add_argument("--detach-degradation-inputs", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    if len(args.config) > 1 and (args.resume or args.initialize):
        parser.error("续训或权重初始化须单独指定一份配置，避免把同一检查点套给不同消融")
    for index, path in enumerate(args.config, 1):
        config = read_json(resolve_path(path))
        for name, (section, key, _) in overrides.items():
            value = getattr(args, name.replace("-", "_"))
            if value is not None:
                config[section][key] = value
        if args.steps is not None:
            config["training"].pop("epochs", None)
        for name, section in (("states", "data"), ("consistency_levels", "loss"),
                              ("structure_levels", "loss"), ("amp", "training"), ("heads", "architecture"),
                              ("detach_degradation_inputs", "architecture")):
            if getattr(args, name) is not None:
                config[section][name] = getattr(args, name)
        if args.seed is not None:
            config["seed"] = args.seed
        if args.print_config:
            print(json.dumps(config, ensure_ascii=False, indent=2))
            continue
        output = resolve_path(args.output)
        if len(args.config) > 1:
            output = output/config.get("ablation", Path(path).stem)
        print(f"开始实验[{index}/{len(args.config)}]：{config['experiment_name']} → {output}", flush=True)
        train_one(config, output, args)
        # 上一组模型已退出作用域，再清空缓存；三组不会同时占显存。
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def train_one(config, output, args):
    """使用论文训练方案；每组独立初始化模型、优化器和随机状态。"""
    output = resolve_path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    seed_everything(config["seed"])
    model = build_model(config).to(device)
    training = config["training"]
    selection = training.get("selection_metric", "mse")
    if selection not in ("mse", "psnr"):
        raise ValueError("选模指标须为mse或psnr")
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"],
                                  weight_decay=training["weight_decay"])
    amp = training["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    criterion = CollaborationLoss(**config["loss"])
    start, best_step = 0, 0
    best_mse, best_psnr = float("inf"), -float("inf")
    if args.resume or args.initialize:
        payload = torch.load(resolve_path(args.resume or args.initialize), map_location="cpu", weights_only=True)
        model.load_state_dict(payload["state_dict"], strict=True)
        if args.resume:
            previous_selection = payload.get("selection_metric", "mse")
            if previous_selection != selection:
                raise ValueError("续训须沿用检查点的选模指标，避免将旧best.pt误当作另一指标的最佳权重")
            optimizer.load_state_dict(payload["optimizer"])
            scaler.load_state_dict(payload["scaler"])
            start = payload["step"]
            best_mse = payload.get("best_validation_mse", best_mse)
            best_psnr = payload.get("best_validation_psnr_db", best_psnr)
            best_step = payload.get("best_step", 0)
            torch.set_rng_state(payload["rng_torch"])
            if device.type == "cuda" and payload.get("rng_cuda"):
                torch.cuda.set_rng_state_all(payload["rng_cuda"])
        del payload
    best = best_psnr if selection == "psnr" else best_mse
    train_data, validation_data = None, None
    try:
        train_data, validation_data = make_dataset(config, True), make_dataset(config, False)
        training["steps"], steps_per_epoch = resolve_training_steps(training, len(train_data))
        shuffled = train_data.position_sampling == "shuffle"
        if training.get("epochs") is not None and not shuffled:
            raise ValueError("按epoch训练须设置data.position_sampling=shuffle，保证每轮完整遍历位置")
        end = min(training["steps"], start+args.stop_after) if args.stop_after else training["steps"]
        if shuffled:
            batches = EpochBatchSampler(len(train_data), training["batch_size"], training["steps"],
                                       config["seed"], start=start, end=end)
            loader = DataLoader(train_data, batch_sampler=batches, num_workers=0,
                pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(config["seed"]))
        else:
            loader = DataLoader(train_data, batch_size=training["batch_size"],
                sampler=range(start*training["batch_size"], end*training["batch_size"]), num_workers=0,
                pin_memory=device.type == "cuda")
        write_json(output/"config.json", config)
        write_json(output/"experiment_settings.txt", {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": config, "selection_metric": selection,
            "parameters_total": sum(p.numel() for p in model.parameters()),
            "parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "sampling": {"position_sampling": train_data.position_sampling,
                "positions": len(train_data), "steps_per_epoch": steps_per_epoch,
                "total_steps": training["steps"], "views_per_group": config["data"]["views"],
                "group_batch_size": training["batch_size"], "tail_batch": "保留" if shuffled else "旧放回批量"},
            "validation": "固定中心裁剪；非零剂量逐图PSNR算术平均，再状态/患者等权",
            "torch": str(torch.__version__)})
        started = time.monotonic()
        model.train()
        skipped_streak = 0
        for step, batch in enumerate(loader, start=start):
            lr = cosine_learning_rate(training, step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            linalg_error = None
            try:
                values, finite = backward_batch(model, criterion, batch, device, step, scaler, amp)
            except torch.linalg.LinAlgError as exc:
                values, finite = {}, False
                linalg_error = str(exc)
            if not finite:
                optimizer.zero_grad(set_to_none=True)
                skipped_streak += 1
                if skipped_streak > 50:
                    raise RuntimeError(f"连续{skipped_streak}步损失非有限/前向失败，疑似模型进入病态，终止训练")
                record = {"step": step+1, "lr": lr, "gradient_norm": None, "skipped": True,
                          "reason": "linalg_singular" if linalg_error else "loss_nonfinite",
                          "detail": linalg_error,
                          "seconds": time.monotonic()-started,
                          "inputs": {k: {"min": float(v.min()), "max": float(v.max()),
                                         "nonfinite": int((~torch.isfinite(v)).sum())}
                                     for k, v in batch.items() if torch.is_tensor(v)},
                          **{k: float(v) for k, v in values.items() if torch.is_tensor(v)
                             and torch.isfinite(v).all() and float(v) == float(v)}}
                with (output/"train.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False)+"\n")
                print(f"第{step+1}步损失非有限/前向失败，已跳过该批次；输入统计：{record['inputs']}", flush=True)
                continue
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip"], error_if_nonfinite=False)
            if not torch.isfinite(norm):
                optimizer.zero_grad(set_to_none=True)
                record = {"step": step+1, "lr": lr, "gradient_norm": None, "skipped": True,
                          "reason": "grad_nonfinite", "seconds": time.monotonic()-started,
                          **{k: float(v) for k, v in values.items()}}
                with (output/"train.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False)+"\n")
                print(f"第{step+1}步梯度范数非有限，已跳过该批次", flush=True)
                continue
            scaler.step(optimizer)
            scaler.update()
            skipped_streak = 0
            completed = step+1
            if completed == start+1 or completed % training["log_every"] == 0 or completed == end:
                record = {"step": completed, "lr": lr, "gradient_norm": float(norm),
                          "seconds": time.monotonic()-started, **{k: float(v) for k, v in values.items()}}
                if shuffled:
                    record["epoch"] = completed//steps_per_epoch + min(
                        (completed % steps_per_epoch)*training["batch_size"], len(train_data))/len(train_data)
                with (output/"train.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False)+"\n")
                print(record, flush=True)
            if completed % training["validate_every"] == 0 or completed == end:
                validation = validate_patches(model, validation_data, device, training["validation_batch_size"])
                score = validation["selection_psnr_db"] if selection == "psnr" else validation["selection_mse"]
                improved = score > best if selection == "psnr" else score < best
                if improved:
                    best, best_step = score, completed
                best_mse = min(best_mse, validation["selection_mse"])
                best_psnr = max(best_psnr, validation["selection_psnr_db"])
                validation.update(step=completed, selection_metric=selection, selection_score=score,
                                  is_best=improved, best_step=best_step)
                write_json(output/f"validation_{completed:06d}.json", validation)
                with (output/"validation.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({k: v for k, v in validation.items()
                        if k not in ("groups", "protocol")}, ensure_ascii=False)+"\n")
                payload = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "config": config, "step": completed,
                    "selection_metric": selection, "best_validation_score": best, "best_step": best_step,
                    "best_validation_mse": best_mse, "best_validation_psnr_db": best_psnr,
                    "rng_torch": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
                save_checkpoint(output/"last.pt", payload)
                if improved:
                    save_checkpoint(output/"best.pt", payload)
                print(f"验证完成：{completed}步，PSNR={validation['selection_psnr_db']:.5f}dB，"
                      f"MSE={validation['selection_mse']:.7g}，最佳{selection}={best:.7g}（{best_step}步）", flush=True)
    finally:
        for dataset in (train_data, validation_data):
            if dataset is not None:
                dataset.close()


if __name__ == "__main__":
    main()
