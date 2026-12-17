"""CoopER 共用骨干：统计stem、结构/退化协作编码器及确定性小波专家。

本文件独立包含网络结构；固定算子集中在tools.tensors。
不同尺度在构造退化残差时停止梯度。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from tools.tensors import (HaarDWT, HaarIDWT, STATISTIC_NAMES,
                           local_observation_statistics, validate_statistical_stem)


def _hidden_channels(channels: int, expansion: float) -> int:
    """把门控分支宽度对齐到 8，便于 GPU 执行。"""
    return max(8, int(math.ceil(channels * expansion / 8.0)) * 8)


class LayerNorm2d(nn.Module):
    """在通道维执行逐像素 LayerNorm。"""

    def __init__(self, channels: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        mean = feature.mean(dim=1, keepdim=True)
        variance = feature.var(dim=1, keepdim=True, unbiased=False)
        normalized = (feature - mean) * torch.rsqrt(variance + self.eps)
        return normalized * self.weight + self.bias


class MDTA(nn.Module):
    """Restormer 风格的通道自注意力，避免对 HW×HW 建立注意力矩阵。"""

    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        if channels % heads:
            raise ValueError("channels 必须能被 heads 整除")
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.norm = LayerNorm2d(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.qkv_local = nn.Conv2d(
            channels * 3,
            channels * 3,
            3,
            padding=1,
            groups=channels * 3,
            padding_mode="reflect",
            bias=False,
        )
        self.project = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = feature.shape
        q, k, v = self.qkv_local(self.qkv(self.norm(feature))).chunk(3, dim=1)
        head_channels = channels // self.heads

        def reshape(value: torch.Tensor) -> torch.Tensor:
            return value.reshape(
                batch, self.heads, head_channels, height * width
            )

        q, k, v = reshape(q), reshape(k), reshape(v)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attention = (q @ k.transpose(-2, -1)) * self.temperature
        attention = attention.softmax(dim=-1)
        output = (attention @ v).reshape(batch, channels, height, width)
        return feature + self.project(output)


class GDFN(nn.Module):
    """点卷积扩展、深度卷积混合和门控收缩组成的局部残差单元。"""

    def __init__(
        self,
        channels: int,
        expansion: float,
        kernel_size: int,
    ) -> None:
        super().__init__()
        hidden = _hidden_channels(channels, expansion)
        padding = kernel_size // 2
        self.norm = LayerNorm2d(channels)
        self.expand = nn.Conv2d(channels, hidden * 2, 1, bias=False)
        self.local = nn.Conv2d(
            hidden * 2,
            hidden * 2,
            kernel_size,
            padding=padding,
            groups=hidden * 2,
            padding_mode="reflect",
            bias=False,
        )
        self.reduce = nn.Conv2d(hidden, channels, 1, bias=False)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        first, second = self.local(self.expand(self.norm(feature))).chunk(2, dim=1)
        update = self.reduce(F.gelu(first) * second)
        return feature + update


class StrongFeatureBlock(nn.Module):
    """每个尺度只使用一次的局部增强、通道注意力和门控 FFN。"""

    def __init__(
        self,
        channels: int,
        heads: int,
        expansion: float,
        local_kernel: int = 5,
    ) -> None:
        super().__init__()
        self.local = GDFN(channels, expansion, local_kernel)
        self.attention = MDTA(channels, heads)
        self.feed_forward = GDFN(channels, expansion, 3)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        feature = self.local(feature)
        feature = self.attention(feature)
        return self.feed_forward(feature)


class Downsample(nn.Module):
    """卷积压缩后 PixelUnshuffle，下采样同时把通道数翻倍。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels % 2:
            raise ValueError("下采样输入通道必须为偶数")
        self.body = nn.Sequential(
            nn.Conv2d(
                channels,
                channels // 2,
                3,
                padding=1,
                padding_mode="reflect",
                bias=False,
            ),
            nn.PixelUnshuffle(2),
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.body(feature)


class Upsample(nn.Module):
    """卷积扩展后 PixelShuffle，上采样同时把通道数减半。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels % 2:
            raise ValueError("上采样输入通道必须为偶数")
        self.body = nn.Sequential(
            nn.Conv2d(
                channels,
                channels * 2,
                3,
                padding=1,
                padding_mode="reflect",
                bias=False,
            ),
            nn.PixelShuffle(2),
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.body(feature)


class SkipFusion(nn.Module):
    """先拼接同尺度跳连，再用廉价点卷积完成通道对齐。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.project = nn.Conv2d(channels * 2, channels, 1, bias=False)

    def forward(
        self,
        decoder_feature: torch.Tensor,
        encoder_feature: torch.Tensor,
    ) -> torch.Tensor:
        return self.project(torch.cat((decoder_feature, encoder_feature), dim=1))


class LowFrequencyExpert(nn.Module):
    """在低分辨率 LL 上使用大核与通道注意力估计低频修正。"""

    def __init__(self, channels: int, heads: int, expansion: float) -> None:
        super().__init__()
        self.body = StrongFeatureBlock(
            channels, heads, expansion, local_kernel=7
        )
        self.to_delta = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.to_delta.weight)

    def forward(self, subband: torch.Tensor) -> torch.Tensor:
        return self.to_delta(self.body(subband))


class DirectionalEdgeExpert(nn.Module):
    """联合处理 LH/HL，并用横向与纵向大核保留方向差异。"""

    def __init__(self, channels: int, heads: int, expansion: float) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.norm = LayerNorm2d(channels)
        self.horizontal = nn.Conv2d(
            channels,
            channels,
            (1, 7),
            padding=(0, 3),
            groups=channels,
            padding_mode="reflect",
            bias=False,
        )
        self.vertical = nn.Conv2d(
            channels,
            channels,
            (7, 1),
            padding=(3, 0),
            groups=channels,
            padding_mode="reflect",
            bias=False,
        )
        self.mix = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.attention = MDTA(channels, heads)
        self.feed_forward = GDFN(channels, expansion, 3)
        self.to_delta = nn.Conv2d(channels, channels * 2, 1, bias=False)
        nn.init.zeros_(self.to_delta.weight)

    def forward(self, edge_subbands: torch.Tensor) -> torch.Tensor:
        feature = self.reduce(edge_subbands)
        normalized = self.norm(feature)
        directional = self.mix(torch.cat(
            (self.horizontal(normalized), self.vertical(normalized)), dim=1
        ))
        feature = feature + directional
        feature = self.attention(feature)
        feature = self.feed_forward(feature)
        return self.to_delta(feature)


class HighFrequencyExpert(nn.Module):
    """用小感受野门控卷积估计 HH 纹理修正。"""

    def __init__(self, channels: int, expansion: float) -> None:
        super().__init__()
        self.body = GDFN(channels, expansion, 3)
        self.to_delta = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.to_delta.weight)

    def forward(self, subband: torch.Tensor) -> torch.Tensor:
        return self.to_delta(self.body(subband))


class WaveletSubbandExpertDecoder(nn.Module):
    """DWT 固定路由三个专家，并把子带修正逆变换回当前尺度。"""

    def __init__(
        self,
        channels: int,
        heads: int,
        expansion: float,
    ) -> None:
        super().__init__()
        self.dwt = HaarDWT()
        self.idwt = HaarIDWT()
        self.low = LowFrequencyExpert(channels, heads, expansion)
        self.edge = DirectionalEdgeExpert(channels, heads, expansion)
        self.high = HighFrequencyExpert(channels, expansion)

    def forward(
        self,
        feature: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, channels, height, width = feature.shape
        packed = self.dwt(feature).reshape(
            batch, channels, 4, height // 2, width // 2
        )
        # HaarDWT 按 [输入通道, 子带] 交错打包，子带维必须显式恢复后再拆分。
        ll, lh, hl, hh = packed.unbind(dim=2)
        delta_ll = self.low(ll)
        delta_lh, delta_hl = self.edge(torch.cat((lh, hl), dim=1)).chunk(2, dim=1)
        delta_hh = self.high(hh)
        delta_packed = torch.stack(
            (delta_ll, delta_lh, delta_hl, delta_hh), dim=2
        ).reshape(batch, channels * 4, height // 2, width // 2)
        spatial_delta = self.idwt(delta_packed)
        restored = feature + spatial_delta
        diagnostics = {
            "low_rms": delta_ll.float().square().mean().sqrt(),
            "edge_rms": torch.cat((delta_lh, delta_hl), dim=1)
            .float().square().mean().sqrt(),
            "high_rms": delta_hh.float().square().mean().sqrt(),
            "spatial_rms": spatial_delta.float().square().mean().sqrt(),
        }
        return restored, diagnostics


@dataclass(frozen=True)
class DirectRestorationConfig:
    base_channels: int = 48
    heads: tuple[int, int, int, int] = (1, 2, 4, 8)
    expansion: float = 2.0

    def __post_init__(self) -> None:
        if self.base_channels <= 0 or self.base_channels % 8:
            raise ValueError("base_channels 必须为能被 8 整除的正数")
        if len(self.heads) != 4 or any(head <= 0 for head in self.heads):
            raise ValueError("heads 必须提供四个正整数")
        channels = [self.base_channels * 2**index for index in range(4)]
        if any(channel % head for channel, head in zip(channels, self.heads)):
            raise ValueError("每个尺度的通道数必须能被对应 heads 整除")
        if self.expansion <= 0:
            raise ValueError("expansion 必须为正数")


class WaveletExpertDecoder(nn.Module):
    """三个尺度均使用 DWT 固定路由的子带专家。"""

    def __init__(self, config: DirectRestorationConfig) -> None:
        super().__init__()
        c0 = config.base_channels
        c1, c2, c3 = c0 * 2, c0 * 4, c0 * 8
        h0, h1, h2, _ = config.heads
        self.up2 = Upsample(c3)
        self.fuse2 = SkipFusion(c2)
        self.WSED2 = WaveletSubbandExpertDecoder(c2, h2, config.expansion)
        self.up1 = Upsample(c2)
        self.fuse1 = SkipFusion(c1)
        self.WSED1 = WaveletSubbandExpertDecoder(c1, h1, config.expansion)
        self.up0 = Upsample(c1)
        self.fuse0 = SkipFusion(c0)
        self.WSED0 = WaveletSubbandExpertDecoder(c0, h0, config.expansion)

    def forward(
        self,
        features: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        e0, e1, e2, feature = features
        feature, stats2 = self.WSED2(self.fuse2(self.up2(feature), e2))
        feature, stats1 = self.WSED1(self.fuse1(self.up1(feature), e1))
        feature, stats0 = self.WSED0(self.fuse0(self.up0(feature), e0))
        return feature, [stats2, stats1, stats0]


class StatisticalBranch(nn.Module):
    """单路stem的轻量残差适配：局部图像＋七图统计→多尺度感知→原通道数。

    没有全局token、归一化层、随机丢弃或额外噪声头。投影零初始化保证初始
    增量为零；此时投影可先学习，上游感知层暂时为零梯度，不等于路径断开。
    """

    def __init__(self, channels: int, width: int = 16, window: int = 7,
                 amplitude_scale: float = .05) -> None:
        super().__init__()
        validate_statistical_stem(width, window, amplitude_scale)
        self.channels = channels
        self.window = window
        self.amplitude_scale = amplitude_scale
        self.sensor_stride = 4
        self.input = nn.Conv2d(3+len(STATISTIC_NAMES), width, 1)
        self.local3 = nn.Conv2d(width, width, 3, padding=1, groups=width,
                                padding_mode="reflect")
        self.local5 = nn.Conv2d(width, width, 5, padding=2, groups=width,
                                padding_mode="reflect")
        self.fuse = nn.Conv2d(2*width, width, 1)
        self.project = nn.Conv2d(width, channels, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, context: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        if (feature.ndim != 4 or context.ndim != 4 or feature.shape[0] != context.shape[0]
                or feature.shape[1] != self.channels or feature.shape[-2:] != context.shape[-2:]):
            raise ValueError("统计stem的原始特征与上下文形状不匹配")
        if min(context.shape[-2:]) < 12 or any(size % self.sensor_stride for size in context.shape[-2:]):
            raise ValueError("统计stem要求高宽为4的倍数且不小于12")
        statistics = local_observation_statistics(context, self.window, self.amplitude_scale)
        observation = F.avg_pool2d(context.float(), self.sensor_stride)
        statistics = F.avg_pool2d(statistics, self.sensor_stride)
        sensed = F.gelu(self.input(torch.cat((observation, statistics), 1).to(self.input.weight.dtype)))
        local = torch.cat((F.gelu(self.local3(sensed)), F.gelu(self.local5(sensed))), dim=1)
        delta = self.project(F.gelu(self.fuse(local)))
        delta = F.interpolate(delta, size=feature.shape[-2:], mode="bilinear", align_corners=False)
        return feature+delta.to(feature.dtype)


@dataclass(frozen=True)
class CooperativeConfig(DirectRestorationConfig):
    degradation_channels: int = 16
    gate_beta: float = 0.2
    detach_degradation_inputs: bool = True
    stem_kind: str = "statistical"
    stem_width: int = 16
    stem_stat_window: int = 7
    stem_stat_scale: float = 0.05
    bottleneck_from_observation: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.degradation_channels < 1:
            raise ValueError("退化特征通道数必须为正数")
        if not 0 <= self.gate_beta < 1:
            raise ValueError("gate_beta 必须位于 [0,1)，保证增益始终为正")
        if self.stem_kind not in ("plain", "statistical"):
            raise ValueError("stem_kind必须为plain或statistical")
        validate_statistical_stem(self.stem_width, self.stem_stat_window, self.stem_stat_scale)


class StructureExpert(nn.Module):
    """局部残差特征专家；不假设已经取得严格解剖不变性。"""

    def __init__(self, channels: int, expansion: float) -> None:
        super().__init__()
        self.local = GDFN(channels, expansion, 5)
        self.feed_forward = GDFN(channels, expansion, 3)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.feed_forward(self.local(feature))


def advance_encoder_initialization(channels, heads, config):
    """按论文训练时的初始化顺序推进随机流，保持同种子的主干与读出权重完全一致。"""
    width = config.degradation_channels
    MDTA(2 * channels, heads)
    nn.Conv2d(2 * channels, width, 1, bias=False)
    GDFN(width, config.expansion, 3)
    nn.Conv2d(width, 3, 1)
    nn.Conv2d(width, 3, 1)


class CooperativeEncoder(nn.Module):
    """三个协作尺度加原样 SFB 瓶颈；瓶颈不产生任何辅助读出。"""

    def __init__(self, config: CooperativeConfig) -> None:
        super().__init__()
        c = config.base_channels
        self.bottleneck_from_observation = config.bottleneck_from_observation
        self.stem = nn.Conv2d(3, c, 3, padding=1, padding_mode="reflect", bias=False)
        for level in range(3):
            channels = c * 2**level
            setattr(self, f"E{level}", StructureExpert(channels, config.expansion))
            advance_encoder_initialization(channels, config.heads[level], config)
            # 保持检查点参数的登记顺序，待完整主干初始化后装入正式频域分支。
            setattr(self, f"deg{level}", nn.Identity())
            # 强度及两个方向的一阶差分读出，仅训练时执行。
            setattr(self, f"structure{level}", nn.Conv2d(channels, 3, 1))
        self.down1, self.down2, self.down3 = Downsample(c), Downsample(2*c), Downsample(4*c)
        self.anatomy_down1, self.anatomy_down2 = Downsample(c), Downsample(2*c)
        self.anatomy_fuse1, self.anatomy_fuse2 = SkipFusion(2*c), SkipFusion(4*c)
        self.B = StrongFeatureBlock(8*c, config.heads[3], config.expansion)
        # 默认无新增参数；启用时仍保留encoder.stem.weight的原始名称及形状。
        self.stem_adapter = None
        if config.stem_kind == "statistical":
            # 隔离新增CPU模块的初始化随机数，不改变既有主干/解码器的初始化序列。
            with torch.random.fork_rng(devices=[]):
                self.stem_adapter = StatisticalBranch(
                    c, config.stem_width, config.stem_stat_window, config.stem_stat_scale)

    def forward(self, context: torch.Tensor, auxiliary: bool) -> tuple:
        raw = self.stem(context)
        if self.stem_adapter is not None:
            raw = self.stem_adapter(context, raw)
        anatomy, gates, statistics, structures = [], [], [], []
        for level in range(3):
            current = getattr(self, f"E{level}")(raw)
            if level:
                previous = getattr(self, f"anatomy_down{level}")(anatomy[-1])
                current = getattr(self, f"anatomy_fuse{level}")(current, previous)
            anatomy.append(current)
            logits, estimate = getattr(self, f"deg{level}")(raw, current, auxiliary)
            gates.append(logits)
            if auxiliary:
                statistics.append(estimate)
                structures.append(getattr(self, f"structure{level}")(current))
            if level < 2:
                # 原始观测金字塔不经过解剖专家，不与其跨层分支混淆。
                raw = getattr(self, f"down{level+1}")(raw)
        # 观测瓶颈对照仅改第三次下采样的输入，三级跳连仍取融合后的结构特征。
        deepest = raw if self.bottleneck_from_observation else anatomy[-1]
        bottleneck = self.B(self.down3(deepest))
        return (*anatomy, bottleneck), gates, statistics, structures


class WSED(WaveletSubbandExpertDecoder):
    """仅调制专家预测的子带修正；原有特征恒等支路保持不变。"""

    def forward(self, feature: torch.Tensor, logits: torch.Tensor,
                beta: float) -> tuple[torch.Tensor, dict]:
        batch, channels, height, width = feature.shape
        ll, lh, hl, hh = self.dwt(feature).reshape(
            batch, channels, 4, height//2, width//2).unbind(2)
        delta_ll = self.low(ll)
        delta_lh, delta_hl = self.edge(torch.cat((lh, hl), 1)).chunk(2, 1)
        delta_hh = self.high(hh)
        if logits.shape != (batch, 3, height//2, width//2):
            raise ValueError("退化门控与子带空间尺寸不匹配")
        gain = 1 + beta * torch.tanh(logits)
        delta_ll = delta_ll * gain[:, 0:1]
        delta_lh, delta_hl = delta_lh * gain[:, 1:2], delta_hl * gain[:, 1:2]
        delta_hh = delta_hh * gain[:, 2:3]
        packed = torch.stack((delta_ll, delta_lh, delta_hl, delta_hh), 2)
        spatial_delta = self.idwt(packed.reshape(batch, channels*4, height//2, width//2))
        diagnostics = {
            "gain_mean": gain.detach().float().mean(),
            "gain_min": gain.detach().amin(),
            "gain_max": gain.detach().amax(),
            "spatial_rms": spatial_delta.detach().float().square().mean().sqrt(),
        }
        return feature + spatial_delta, diagnostics


class CooperativeDecoder(WaveletExpertDecoder):
    """保留原版解码器命名与全部专家参数，便于检查及迁移权重。"""

    def __init__(self, config: CooperativeConfig) -> None:
        super().__init__(config)
        self.beta = config.gate_beta
        for level in range(3):
            setattr(self, f"WSED{level}", WSED(
                config.base_channels * 2**level, config.heads[level], config.expansion))

    def forward(self, features: tuple, gates: list) -> tuple:
        feature, diagnostics = features[-1], []
        for level in (2, 1, 0):
            feature = getattr(self, f"fuse{level}")(
                getattr(self, f"up{level}")(feature), features[level])
            feature, stats = getattr(self, f"WSED{level}")(feature, gates[level], self.beta)
            diagnostics.append(stats)
        return feature, diagnostics


class CooperativeRestorationModel(nn.Module):
    """与 WRE3 一致的三层上下文输入、中心层残差输出接口。"""

    def __init__(self, config: CooperativeConfig | None = None) -> None:
        super().__init__()
        self.config = config or CooperativeConfig()
        self.encoder = CooperativeEncoder(self.config)
        self.decoder = CooperativeDecoder(self.config)
        self.head = nn.Conv2d(self.config.base_channels, 1, 3, padding=1,
                              padding_mode="reflect", bias=True)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, context: torch.Tensor, return_aux: bool = False) -> tuple:
        if context.ndim != 4 or context.shape[1] != 3:
            raise ValueError("输入必须为 [B,3,H,W]")
        if any(size < 32 or size % 8 for size in context.shape[-2:]):
            raise ValueError("输入高宽必须均不小于 32，且为 8 的倍数")
        features, gates, statistics, structures = self.encoder(context, return_aux)
        decoded, diagnostics = self.decoder(features, gates)
        residual = self.head(decoded)
        output = {"predicted_residual": residual, "expert_diagnostics": diagnostics}
        if return_aux:
            # 明确不暴露瓶颈特征，不在瓶颈挂接一致性或统计监督。
            output.update(anatomy=features[:3], statistics=statistics,
                          structure=structures, gate_logits=gates)
        return context[:, 1:2] + residual, output



