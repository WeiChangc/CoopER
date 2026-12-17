"""集中评价：全图HU配对指标、逐图算术汇总及局部频谱测量。"""
from collections import defaultdict

import numpy as np
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity


def log_filter(image):
    """15×15、σ1.5的LoG，去掉离散核残留的直流响应。"""
    image = np.asarray(image, dtype=np.float64)
    sigma, truncate = 1.5, 7/1.5
    dc = ndi.gaussian_laplace(np.ones((1, 1)), sigma, truncate=truncate, mode="reflect")[0, 0]
    return ndi.gaussian_laplace(image, sigma, truncate=truncate, mode="reflect")-dc*image


def paired_metrics(image, reference, hu_min=-1024, hu_max=3072):
    """双方同窗截断；SSIM使用完整reflect边界图均值，不裁掉五像素边缘。"""
    if hu_max <= hu_min:
        raise ValueError("评价HU上限必须大于下限")
    image, reference = [np.clip(np.asarray(v, dtype=np.float64), hu_min, hu_max) for v in (image, reference)]
    if image.ndim != 2 or image.shape != reference.shape or min(image.shape) < 11:
        raise ValueError("配对指标需要同形二维图像，边长至少11")
    error = image-reference
    mse = float(np.mean(error**2))
    _, ssim_map = structural_similarity(reference, image, data_range=hu_max-hu_min,
        gaussian_weights=True, sigma=1.5, win_size=11, use_sample_covariance=False, full=True)
    reference_norm = float(np.linalg.norm(log_filter(reference)))
    return {"psnr_db": float(10*np.log10((hu_max-hu_min)**2/mse)) if mse else float("inf"),
            "ssim": float(ssim_map.mean()), "rmse_hu": float(np.sqrt(mse)),
            "hfen_pct": float(100*np.linalg.norm(log_filter(error))/reference_norm) if reference_norm > 1e-12 else None}


def summarize(rows, keys=("patient", "state", "kind")):
    """每项指标分别对逐图值求算术平均；不从合并MSE反推PSNR。"""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in groups.items():
        result = {**dict(zip(keys, key)), "slices": len(group)}
        for metric in ("psnr_db", "ssim", "rmse_hu", "hfen_pct"):
            values = [r[metric] for r in group if r[metric] is not None]
            result[metric] = float(np.mean(values)) if values else None
        output.append(result)
    return output


def nps_2d(image, rois, patch=64, detrend_deg=3, pixel_mm=(1, 1)):
    """给定固定ROI中心(y,x)，多项式去趋势＋Hann窗；单位HU²·mm²。

    患者自然纹理会进入谱，不将这一描述量称为经过模体标定的纯噪声NPS。
    返回未fftshift的二维谱及fx/fy；各方法应复用同一ROI列表。
    """
    image = np.asarray(image, dtype=np.float64)
    py, px = np.broadcast_to(pixel_mm, (2,))
    y, x = np.mgrid[:patch, :patch]
    y, x = 2*y/(patch-1)-1, 2*x/(patch-1)-1
    design = np.stack([(y**(d-i)*x**i).ravel() for d in range(detrend_deg+1) for i in range(d+1)], 1)
    window = np.outer(np.hanning(patch), np.hanning(patch))
    powers = []
    radius = patch//2
    for cy, cx in rois:
        region = image[cy-radius:cy-radius+patch, cx-radius:cx-radius+patch]
        if region.shape != (patch, patch):
            raise ValueError("NPS窗口超出图像范围")
        trend = design @ np.linalg.lstsq(design, region.ravel(), rcond=None)[0]
        residual = region-trend.reshape(patch, patch)
        powers.append(py*px*np.abs(np.fft.fft2(residual*window))**2/np.sum(window**2))
    power = np.mean(powers, axis=0) if powers else np.full((patch, patch), np.nan)
    return power, np.fft.fftfreq(patch, px), np.fft.fftfreq(patch, py)


def calibration_metrics(image_hu, reference_hu, device="cuda"):
    """校准评估窗口 [−1000,2000] HU，11×11 高斯核，反射填充，逐点截取 SSIM 后全图平均。"""
    import torch
    from torch.nn import functional as F

    def unit_image(image):
        scaled = np.clip((np.asarray(image, dtype=np.float32) + 1000) / 3000, 0, 1)
        return torch.as_tensor(scaled, device=device)[None, None]

    a, b = unit_image(image_hu), unit_image(reference_hu)
    positions = torch.arange(-5, 6, dtype=torch.float32)
    weights = torch.exp(-positions.square() / (2 * 1.5**2))
    weights /= weights.sum()
    kernel = torch.outer(weights, weights).to(a)[None, None]

    def filter2d(image, kernel):
        return F.conv2d(F.pad(image, (5, 5, 5, 5), mode="reflect"), kernel)

    ma, mb = filter2d(a, kernel), filter2d(b, kernel)
    va = filter2d(a * a, kernel) - ma.square()
    vb = filter2d(b * b, kernel) - mb.square()
    cov = filter2d(a * b, kernel) - ma * mb
    ssim = ((2 * ma * mb + .01**2) * (2 * cov + .03**2)
            / ((ma.square() + mb.square() + .01**2) * (va + vb + .03**2)))
    mse = (a - b).square().mean()
    return (10 * (1 / mse).log10()).item(), ssim.clamp(0, 1).mean().item(), mse.sqrt().item()
