"""共享训练工具：按轮位置采样、学习率及多视图反传。"""
import math

import torch
from torch.utils.data import Sampler



class EpochBatchSampler(Sampler):
    """每轮无放回打乱全部位置；尾批保留，支持按已完成更新数续跑。

    传给数据集的索引为“轮号×位置数＋位置”，使每轮重新生成裁剪与增强。
    独立生成器不消耗模型随机流；续跑只跳过已完成批次，不重读其影像。
    """

    def __init__(self, size, batch_size, steps, seed, start=0, end=None):
        if size < 1 or batch_size < 1:
            raise ValueError("训练位置数和批量须为正数")
        self.size, self.batch_size = size, batch_size
        self.steps_per_epoch = math.ceil(size / batch_size)
        self.seed, self.start = seed, start
        self.end = steps if end is None else min(steps, end)

    def __len__(self):
        return max(0, self.end - self.start)

    def __iter__(self):
        first_epoch = self.start // self.steps_per_epoch
        last_epoch = math.ceil(self.end / self.steps_per_epoch)
        for epoch in range(first_epoch, last_epoch):
            generator = torch.Generator().manual_seed(self.seed + epoch)
            order = torch.randperm(self.size, generator=generator).tolist()
            offset = epoch * self.steps_per_epoch
            for batch in range(max(0, self.start - offset),
                               min(self.steps_per_epoch, self.end - offset)):
                positions = order[batch*self.batch_size:(batch+1)*self.batch_size]
                yield [epoch*self.size + position for position in positions]


def resolve_training_steps(training, size):
    """有epochs时按实际位置数换算更新数；没有则保持旧steps配置。"""
    batch_size = training["batch_size"]
    if size < 1 or batch_size < 1:
        raise ValueError("训练位置数和批量须为正数")
    steps_per_epoch = math.ceil(size / batch_size)
    epochs = training.get("epochs")
    if epochs is not None and (epochs < 1 or int(epochs) != epochs):
        raise ValueError("epochs须为正整数")
    steps = int(epochs)*steps_per_epoch if epochs is not None else training["steps"]
    return steps, steps_per_epoch


def cosine_learning_rate(training, step):
    """按更新数余弦退火；未设置下限时与旧训练公式一致。"""
    initial = training["learning_rate"]
    minimum = training.get("minimum_learning_rate", 0.0)
    if not 0 <= minimum <= initial:
        raise ValueError("最低学习率须在0与初始学习率之间")
    return minimum+(initial-minimum)*0.5*(1+math.cos(math.pi*step/training["steps"]))


def backward_batch(model, criterion, batch, device, step, scaler, amp=False):
    """返回(values, finite)。finite=False表示损失非有限，调用方应跳过本步更新。"""
    context = batch["context"].flatten(0, 1).to(device)
    clean, target = batch["clean"].to(device), batch["target"].to(device)
    views = batch["context"].shape[1]
    with torch.autocast(device.type, enabled=amp):
        predicted, auxiliary = model(context, return_aux=True)
    loss, values = criterion(predicted, auxiliary, clean, views, step, target=target)
    if not torch.isfinite(loss):
        return values, False
    scaler.scale(loss).backward()
    return values, True
