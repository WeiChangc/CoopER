"""模型加载、随机状态和推理；检查点直接按张量名称加载，不核验内容哈希。"""
import random

import numpy as np
import torch

from src.model import CooperativeConfig
from tools.io import read_json, resolve_path


def build_model(config):
    """按训练配置构建 CoopER。"""
    from src.spectral import CoopER
    if config["model"] not in {"cooper", "r3_spectral_residual"}:
        raise ValueError(f"不支持的模型 {config['model']}")
    architecture = dict(config["architecture"])
    # 已归档权重的配置包含基类字段，正式频域差分模型的前向固定采用 O−A。
    architecture.pop("degradation_input", None)
    architecture.pop("gate_mode", None)
    return CoopER(CooperativeConfig(**architecture))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


def load_model(name_or_path, device="cpu", registry="configs/models.json"):
    """通过模型名定位权重，也接受检查点路径。"""
    records = read_json(resolve_path(registry))
    path = resolve_path(records.get(name_or_path, name_or_path))
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(payload["config"])
    model.load_state_dict(payload["state_dict"], strict=True)
    model.checkpoint_path = str(path)
    model.checkpoint_step = payload["step"]
    return model.to(device).eval(), payload["config"]


def save_checkpoint(path, payload):
    """临时文件替换用于避免中断破坏last权重，不扫描或核验训练数据。"""
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.inference_mode()
def predict_batch(model, contexts, device):
    prediction, _ = model(torch.as_tensor(np.asarray(contexts), dtype=torch.float32, device=device))
    return prediction[:, 0].float().cpu().numpy()*2048+1024


def make_dataset(config, training=True):
    """新配置直接给来源列表；旧检查点仅在此翻译数据字段，不调用旧数据类。"""
    from src.dataset import CTPatchDataset
    data = config["data"]
    key = "train" if training else "validation"
    if key in data:
        sources = data[key]
    else:
        source = {"root": data["root"], "patients": data[f"{key}_patients"], "format": "simulation",
                  "input_base": "r" if data.get("input_reconstruction") == "matched_fbp" else "x",
                  "target": "x" if data.get("restoration_target", "original_ndct") == "original_ndct" else "r"}
        if data.get("restoration_reference_root"):
            source["fbp_root"] = data["restoration_reference_root"]
        sources = [source]
    return CTPatchDataset(sources, states=data["states"], views=data["views"], crop_size=data["crop_size"],
        training=training, seed=config["seed"], sampling=data.get("sampling", "all" if
            data.get("state_sampling", "all_conditions") == "all_conditions" else "random"),
        limit_rows=data.get("train_limit_rows" if training else "validation_limit_rows", 0),
        position_sampling=data.get("position_sampling", "replacement"))
