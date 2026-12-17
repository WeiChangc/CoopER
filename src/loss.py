"""冻结主线的恢复、六对一致性与结构读出损失。"""
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

from tools.tensors import barlow_twins, centered_cosine, flatten_pixels, structure_target


class CollaborationLoss(nn.Module):
    """四视图逐图计算六对一致性，再对视图对平均，最后按尺度加权。

    clean始终表示原始NDCT x，用于结构读出监督；target是显式恢复目标。
    退化门控只由恢复损失学习，不增加显式噪声能量监督。
    """

    def __init__(self, consistency=0.0002, structure=0.01, mode="bt",
                 consistency_levels=(0.2, 0.3, 0.5), structure_levels=(0.2, 0.3, 0.5),
                 bt_lambda=0.05, eps=1e-4, min_samples=256,
                 warmup_steps=200, ramp_steps=800):
        super().__init__()
        self.consistency, self.structure, self.mode = consistency, structure, mode
        self.consistency_levels, self.structure_levels = consistency_levels, structure_levels
        self.bt_lambda, self.eps, self.min_samples = bt_lambda, eps, min_samples
        self.warmup, self.ramp = warmup_steps, ramp_steps
        if mode not in {"bt", "cosine", "pearson"}:
            raise ValueError("一致性模式须为bt、cosine或pearson")
        if len(consistency_levels) != 3 or len(structure_levels) != 3:
            raise ValueError("三尺度损失各需要三个权重")

    def forward(self, prediction, auxiliary, clean, views, step=0, target=None):
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            return self._forward(prediction, auxiliary, clean, views, step, target)

    def _forward(self, prediction, auxiliary, clean, views, step, target):
        batch = clean.shape[0]
        original = clean[:, None].expand(-1, views, -1, -1, -1).flatten(0, 1).float()
        desired = original if target is None else target[:, None].expand(-1, views, -1, -1, -1).flatten(0, 1).float()
        if prediction.shape != desired.shape:
            raise ValueError("预测须按[B,V]顺序展平，且与恢复目标同形")
        restoration = F.mse_loss(prediction.float(), desired)
        consistency = restoration.new_zeros(())
        structure = restoration.new_zeros(())
        details = {}
        for level, (feature, readout) in enumerate(zip(auxiliary["anatomy"], auxiliary["structure"])):
            grouped = feature.float().unflatten(0, (batch, views))
            penalties = []
            if self.consistency:
                for first, second in combinations(range(views), 2):
                    per_image = []
                    for a, b in zip(grouped[:, first], grouped[:, second]):
                        if self.mode != "cosine" and a.shape[-2]*a.shape[-1] < self.min_samples:
                            continue
                        a, b = flatten_pixels(a[None]), flatten_pixels(b[None])
                        if self.mode == "bt":
                            per_image.append(barlow_twins(a, b, self.bt_lambda, self.eps))
                        elif self.mode == "pearson":
                            per_image.append(1-centered_cosine(a, b))
                        else:
                            per_image.append((1-F.cosine_similarity(a, b, dim=1)).mean())
                    if per_image:
                        penalties.append(torch.stack(per_image).mean())
                if penalties:
                    component = torch.stack(penalties).mean()
                    consistency = consistency+self.consistency_levels[level]*component
                    details[f"consistency_l{level}"] = component.detach()
            if self.structure:
                component = F.smooth_l1_loss(readout.float(), structure_target(original, readout.shape[-2:]))
                structure = structure+self.structure_levels[level]*component
            details[f"view_pairs_l{level}"] = len(penalties)
        ramp = (min(1.0, max(0.0, (step-self.warmup)/max(1, self.ramp)))
                if self.ramp else float(step >= self.warmup))
        total = restoration+ramp*(self.consistency*consistency+self.structure*structure)
        return total, {"restoration": restoration.detach(), "consistency": consistency.detach(),
                       "structure": structure.detach(), "total": total.detach(),
                       "anatomy_ramp": ramp, **details}
