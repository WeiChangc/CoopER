"""可复用张量算子：小波、局部统计提示、结构目标与跨视图相关性。"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

STATISTIC_NAMES = ("局部均值", "去均值残差幅值", "邻层差幅值", "平滑梯度幅值",
                   "前邻层差异标记", "后邻层差异标记", "归一化边界触及率")


def validate_statistical_stem(width, window, amplitude_scale):
    """只检查会造成卷积形状或除法错误的参数。"""
    if width < 1 or window < 3 or window % 2 == 0 or amplitude_scale <= 0:
        raise ValueError("统计宽度须为正，窗口须为不小于3的奇数，幅值尺度须为正")


class HaarDWT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weight = torch.tensor(
            [
                [[[0.5, 0.5], [0.5, 0.5]]],   # LL 低频轮廓
                [[[-0.5, -0.5], [0.5, 0.5]]], # LH 水平高频
                [[[-0.5, 0.5], [-0.5, 0.5]]], # HL 垂直高频
                [[[0.5, -0.5], [-0.5, 0.5]]], # HH 对角高频
            ],
            dtype=torch.float32,
        )
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"期望 [B,C,H,W]，实际得到 {tuple(x.shape)}")
        b, c, h, w = x.shape
        if h % 2 or w % 2:
            raise ValueError("HaarDWT 需要偶数空间尺寸")
        coeffs = F.conv2d(x.reshape(b * c, 1, h, w), self.weight, stride=2)
        # coeffs 的逻辑形状为 [B, C, 4, H/2, W/2]。这里仅压平 C 与子带维，
        # 所以每四个连续输出通道属于同一个输入通道。
        return coeffs.reshape(b, 4 * c, h // 2, w // 2)


class HaarIDWT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weight = torch.tensor(
            [
                [[[0.5, 0.5], [0.5, 0.5]]],
                [[[-0.5, -0.5], [0.5, 0.5]]],
                [[[-0.5, 0.5], [-0.5, 0.5]]],
                [[[0.5, -0.5], [-0.5, 0.5]]],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] % 4:
            raise ValueError(f"期望 [B,4C,H,W] 小波系数，实际得到 {tuple(x.shape)}")
        b, c4, h, w = x.shape
        c = c4 // 4
        # 还原与 HaarDWT 一致的 [输入通道, 四子带] 交错布局。
        spatial = F.conv_transpose2d(x.reshape(b * c, 4, h, w), self.weight, stride=2)
        return spatial.reshape(b, c, h * 2, w * 2)


def _box_mean(value: torch.Tensor, window: int) -> torch.Tensor:
    """反射边界的固定局部均值，不使用整图池化。"""
    padding = window//2
    return F.avg_pool2d(F.pad(value, (padding,)*4, mode="reflect"), window, stride=1)


def _safe_amplitude(square: torch.Tensor) -> torch.Tensor:
    """平滑的非负幅值：常量附近数值稳定，避免sqrt(0)产生无穷梯度。"""
    epsilon = 1e-8
    return ((square.clamp_min(0)+epsilon).sqrt()-math.sqrt(epsilon)).clamp_min(0)


def local_standard_deviation(value: torch.Tensor, window: int = 3) -> torch.Tensor:
    """对每通道做局部均值池化，读出去均值后的波动幅值。"""
    value = value.float()
    mean = _box_mean(value, window)
    return _safe_amplitude(_box_mean(value.square(), window) - mean.square())


def radial_power_profile(value: torch.Tensor, bins: int) -> torch.Tensor:
    """汇总二维傅里叶谱的径向平均功率和能量占比，频率单位为周期/特征像素。"""
    height, width = value.shape[-2:]
    # 用单精度支持不同尺寸及混合精度训练。直流项不参与频谱条件。
    with torch.autocast(device_type=value.device.type, enabled=False):
        value = value.float()
        centered = value - value.mean(dim=(-2, -1), keepdim=True)
        spectrum = torch.fft.rfft2(centered, norm="ortho")
        power = (spectrum.real.square() + spectrum.imag.square()).mean(dim=1)

        fy = torch.fft.fftfreq(height, device=value.device, dtype=torch.float32)
        fx = torch.fft.rfftfreq(width, device=value.device, dtype=torch.float32)
        radius = (fy[:, None].square() + fx.square()).sqrt()
        edges = torch.linspace(0, math.sqrt(0.5), bins + 1, device=value.device,
                               dtype=torch.float32)
        index = torch.bucketize(radius.flatten(), edges[1:-1])
        shells = F.one_hot(index, num_classes=bins).to(power.dtype)

        # 实数半谱只保留了横向频率的一侧。补计省去的共轭频点，并去除直流项。
        multiplicity = torch.where((fx == 0) | (fx == 0.5), 1.0, 2.0)
        weights = shells * (multiplicity * (radius > 0)).reshape(-1, 1)
        energy = power.flatten(1) @ weights
        mean_power = energy / weights.sum(dim=0).clamp_min(1.0)
        energy_fraction = energy / energy.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return torch.cat((mean_power.log1p(), energy_fraction), dim=1)


def local_observation_statistics(context: torch.Tensor, window: int = 7,
                                 amplitude_scale: float = .05) -> torch.Tensor:
    """从归一化的前、中心、后三层产生七张局部提示图。

    层间差同时包含随机扰动与解剖沿z变化，残差幅值同时包含纹理与噪声；
    二者均不称作物理噪声标准差。局部边界触及率也不能证明原始HU已截断。
    可区分标记只描述该窗口是否存在邻层差异，不冒充扫描元数据的有效性标记。
    固定算子保留计算图，不增加detach、辅助读出或监督目标。
    """
    if context.ndim != 4 or context.shape[1] != 3 or not context.is_floating_point():
        raise ValueError("局部统计要求浮点[B,3,H,W]三层上下文")
    if min(context.shape[-2:]) <= window//2 or min(context.shape[-2:]) < 2:
        raise ValueError("输入尺寸不足以计算反射边界局部统计")
    # 统计在原分辨率、单精度计算，随后才进入低分辨率感知模块。
    with torch.autocast(device_type=context.device.type, enabled=False):
        image = context.float()
        previous, center, following = image[:, :1], image[:, 1:2], image[:, 2:3]
        mean = _box_mean(center, window)
        # 这是局部高通残差的RMS代理，不是原窗口的总体标准差。
        roughness = _safe_amplitude(_box_mean((center-mean).square(), window))
        previous_difference = _box_mean((previous-center).abs(), window)
        following_difference = _box_mean((following-center).abs(), window)
        previous_valid = (previous_difference > 1e-6).float()
        following_valid = (following_difference > 1e-6).float()
        difference = center-.5*(previous+following)
        inter_slice = _box_mean(difference.abs(), window)*previous_valid*following_valid
        smooth = _box_mean(center, 3)
        dx = F.pad(smooth[..., 1:]-smooth[..., :-1], (0, 1, 0, 0), mode="replicate")
        dy = F.pad(smooth[..., 1:, :]-smooth[..., :-1, :], (0, 0, 0, 1), mode="replicate")
        gradient = _safe_amplitude(dx.square()+dy.square())
        boundary = ((image <= -1+1e-6) | (image >= 1-1e-6)).float().mean(1, keepdim=True)
        boundary = _box_mean(boundary, window).clamp(0, 1)
        return torch.cat((mean, torch.log1p(roughness/amplitude_scale),
                          torch.log1p(inter_slice/amplitude_scale),
                          torch.log1p(gradient/amplitude_scale), previous_valid,
                          following_valid, boundary), dim=1)


def structure_target(reference: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """监督局部参考强度和一阶差分，不使用器官或分割标注。"""
    intensity = F.adaptive_avg_pool2d(reference.float(), size)
    dx = F.pad(intensity[..., 1:] - intensity[..., :-1], (0, 1, 0, 0))
    dy = F.pad(intensity[..., 1:, :] - intensity[..., :-1, :], (0, 0, 0, 1))
    return torch.cat((intensity, dx, dy), dim=1)


def flatten_pixels(feature: torch.Tensor) -> torch.Tensor:
    """将[N,C,H,W]展平为[N*H*W,C]；不表示这些像素统计独立。"""
    if feature.ndim != 4:
        raise ValueError("特征必须为[N,C,H,W]")
    return feature.float().permute(0, 2, 3, 1).reshape(-1, feature.shape[1])


def centered_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """对[M,C]沿M去均值，再逐通道算空间相关；常量通道记0并另报占比。"""
    left, right = a.float()-a.float().mean(0), b.float()-b.float().mean(0)
    return F.cosine_similarity(left, right, dim=0, eps=eps).mean()


def effective_rank(channels_by_samples: torch.Tensor) -> torch.Tensor:
    """归一化协方差参与率：高值表示秩较充分，低值表示低秩，常量记0。

    使用C×C Gram矩阵的迹与Frobenius范数，不做逐步SVD。
    分母固定为通道数C；当样本不足时，最大可达值也会小于1。
    """
    centered = channels_by_samples.float()-channels_by_samples.float().mean(1, keepdim=True)
    gram = centered @ centered.T / max(1, centered.shape[1])
    return gram.trace().square() / (len(gram)*gram.square().sum()).clamp_min(1e-30)


def barlow_twins(a: torch.Tensor, b: torch.Tensor, lam: float = 0.05,
                 eps: float = 1e-4) -> torch.Tensor:
    """接收[M,C]，计算对角误差均值＋lam×非对角平方均值。

    保留待审版的双均值归一化，lam的含义是两个均值的相对权重。
    这不等于原版求和损失整体除以C；相对后者的有效lam为lam/(C−1)。
    不能据此声称与余弦同量级、直接继承旧权重，或保证避免精确常量驻点。
    """
    if a.ndim != 2 or b.shape != a.shape or min(a.shape) < 1:
        raise ValueError("互相关要求形状相同的非空[M,C]")
    with torch.autocast(device_type=a.device.type, enabled=False):
        a, b = a.float(), b.float()
        za = (a-a.mean(0))/(a.std(0, unbiased=False)+eps)
        zb = (b-b.mean(0))/(b.std(0, unbiased=False)+eps)
        cross = za.T @ zb/a.shape[0]
        diagonal = torch.diagonal(cross)
        invariant = (1-diagonal).square().mean()
        channels = cross.shape[0]
        redundant = (cross-torch.diag_embed(diagonal)).square().sum()/max(1, channels*(channels-1))
        return invariant+lam*redundant
