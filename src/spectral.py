"""在 CoopER 中以小波局部统计、傅里叶谱和结构交叉注意力生成增益。"""

import torch
from torch import nn
from torch.nn import functional as F

from src.model import CooperativeRestorationModel, CooperativeConfig, GDFN
from tools.tensors import HaarDWT, local_standard_deviation, radial_power_profile


class SubbandCrossAttention(nn.Module):
    """每个位置的四个查询子带读取同位置的四个参考子带。"""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.key_value = nn.Linear(width, 2 * width)
        self.scale = width ** -0.5

    def forward(self, query: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        # 张量形状为 [B, H/2, W/2, 4, C]，只在子带维计算 4×4 注意力。
        key, value = self.key_value(reference).chunk(2, dim=-1)
        scores = (query @ key.transpose(-1, -2)) * self.scale
        return scores.softmax(dim=-1) @ value


class DegradationGainExpert(nn.Module):
    """把局部波动、整幅输入的谱和子带上下文融入同一个增益预测器。"""

    def __init__(self, channels: int, config: CooperativeConfig) -> None:
        super().__init__()
        self.width = width = config.degradation_channels
        self.detach_inputs = config.detach_degradation_inputs
        self.spectral_bins = 6

        self.observation_projection = nn.Conv2d(channels, width, 1, bias=False)
        self.anatomy_projection = nn.Conv2d(channels, width, 1, bias=False)
        self.dwt = HaarDWT()
        self.query = nn.Linear(2 * width, width)
        self.spectral_condition = nn.Sequential(
            nn.Linear(2 * self.spectral_bins, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, 4 * width),
        )
        self.band_embedding = nn.Parameter(torch.empty(4, width))
        nn.init.normal_(self.band_embedding, std=0.02)
        self.attention = SubbandCrossAttention(width)

        # 合并四个子带的查询与注意力读出，让每个增益能使用所有子带的信息。
        self.expert = nn.Sequential(
            nn.Conv2d(8 * width, 2 * width, 1, bias=False),
            GDFN(2 * width, config.expansion, 3),
        )
        self.gate = nn.Conv2d(2 * width, 3, 1)
        self.statistics = nn.Conv2d(2 * width, 3, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, noisy: torch.Tensor, anatomy: torch.Tensor,
                auxiliary: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        # 残差输入停止梯度。分支内的投影、注意力和增益仍由恢复损失训练。
        if self.detach_inputs:
            noisy, anatomy = noisy.detach(), anatomy.detach()
        residual = noisy - anatomy
        observation = self.observation_projection(residual)
        reference = self.anatomy_projection(residual)
        batch, _, height, width = observation.shape
        band_height, band_width = height // 2, width // 2

        # Haar 系数按输入通道和 LL、LH、HL、HH 交错排列，先还原子带轴。
        bands = self.dwt(torch.cat((observation, reference), dim=1))
        observation_bands, reference_bands = bands.reshape(
            batch, 2, self.width * 4, band_height, band_width).unbind(dim=1)
        fluctuation = local_standard_deviation(observation_bands).to(observation_bands.dtype)
        observation_tokens = self.band_tokens(observation_bands)
        fluctuation_tokens = self.band_tokens(fluctuation)
        reference_tokens = self.band_tokens(reference_bands)

        # 频谱为每张输入提供四个查询偏置，局部池化仍保留每个位置的差异。
        profile = radial_power_profile(observation, self.spectral_bins).to(observation.dtype)
        spectral = self.spectral_condition(profile).reshape(batch, 1, 1, 4, self.width)
        query = self.query(torch.cat((observation_tokens, fluctuation_tokens), dim=-1))
        band_embedding = self.band_embedding.to(query.dtype)
        query = query + band_embedding + spectral.to(query.dtype)
        context = self.attention(query, reference_tokens + band_embedding)
        fused = torch.cat((query, context), dim=-1).flatten(-2).permute(0, 3, 1, 2)
        degradation = self.expert(fused)

        # 三张空间图分别给低频、两个方向带共用的方向专家、以及高频专家。
        logits = self.gate(degradation)
        statistics = F.softplus(self.statistics(degradation)) if auxiliary else None
        return logits, statistics

    def band_tokens(self, coefficients: torch.Tensor) -> torch.Tensor:
        """把通道交错的 Haar 系数整理成每个位置四个子带标记。"""
        batch, _, height, width = coefficients.shape
        return coefficients.reshape(batch, self.width, 4, height, width).permute(0, 3, 4, 2, 1)


class CoopER(CooperativeRestorationModel):
    """三个尺度共享频域残差调制的设计。"""

    def __init__(self, config: CooperativeConfig | None = None) -> None:
        super().__init__(config)
        # 使同种子下的主干初值不受新增分支初始化影响。
        with torch.random.fork_rng(devices=[]):
            for level in range(3):
                channels = self.config.base_channels * 2 ** level
                branch = DegradationGainExpert(channels, self.config)
                setattr(self.encoder, f"deg{level}", branch)
