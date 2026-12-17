"""统一的投影域泊松/高斯加噪与扇束FBP；不按器官分叉算法。"""
from dataclasses import dataclass
import math
import zlib

import numpy as np


@dataclass(frozen=True)
class ProjectionGeometry:
    size: int
    fov_mm: float
    detector_count: int = 672
    detector_spacing_mm: float = 1.85
    angles: int = 1152
    source_detector_distance_mm: float = 1361.2
    object_detector_distance_mm: float = 615.18
    filter_type: str = "ram-lak"

    @classmethod
    def from_image(cls, shape, pixel_spacing_mm, **options):
        """保留原生FOV；按扇束切线需要扩展探测器，避免截断投影。"""
        if shape[0] != shape[1] or not np.isclose(*pixel_spacing_mm):
            raise ValueError("当前扇束算子需要方形、等距像素输入")
        size, fov = shape[0], shape[0]*pixel_spacing_mm[0]
        base = cls(size, fov, **options)
        dsd, dod = base.source_detector_distance_mm, base.object_detector_distance_mm
        dso, radius = dsd-dod, fov/2
        if dso <= radius:
            raise ValueError("成像FOV超过当前扇束几何范围")
        required = 2*dsd*radius/math.sqrt(dso*dso-radius*radius)
        bins = max(base.detector_count, 32*math.ceil(required/base.detector_spacing_mm/32))
        return cls(**{**base.__dict__, "detector_count": bins})


def sample_seed(seed, patient, z, dose):
    """标识仅用于确定性随机采样；不是文件校验。"""
    key = zlib.crc32(f"{patient}|{float(dose).hex()}".encode())
    return int(np.random.SeedSequence([seed, key, z]).generate_state(1)[0])


def realization_rng(seed, namespace, patient, z, dose, view, stream=0):
    """按来源/患者/真实层号/剂量/视图定位独立随机流，不依赖生成顺序。

    保留SeedSequence的完整状态，不先压成32位标量；CRC只编码名称，不用于文件核验。
    """
    name=zlib.crc32(f'{namespace}|{patient}'.encode('utf-8'))
    bits=int(np.asarray(float(dose),dtype=np.float64).view(np.uint64))
    return np.random.default_rng(np.random.SeedSequence([
        int(seed),name,int(z),bits&0xffffffff,bits>>32,int(view),int(stream)]))


def detector_shift_trajectory(angles, std_px, max_abs_px, smooth_angles, rng):
    """角向平滑的探测器偏移，单位为探测器像素；限幅后实际统计另行记录。"""
    from scipy.ndimage import gaussian_filter1d
    if angles<2 or std_px<0 or max_abs_px<=0 or smooth_angles<0:
        raise ValueError('角度数至少2，偏移标准差/平滑宽度非负，限幅须为正')
    if std_px==0:
        return np.zeros(angles,dtype=np.float32)
    trajectory=rng.normal(size=angles)
    if smooth_angles:
        trajectory=gaussian_filter1d(trajectory,smooth_angles,mode='wrap')
    trajectory-=trajectory.mean()
    trajectory*=std_px/trajectory.std()
    return np.clip(trajectory,-max_abs_px,max_abs_px).astype(np.float32)


def shift_projection(clean, shifts):
    """只移动每角度的探测器采样位置；正偏移与逐行shift(order=1)同号。"""
    from scipy.ndimage import map_coordinates
    clean=np.asarray(clean,dtype=np.float32);shifts=np.asarray(shifts)
    if clean.ndim!=2 or shifts.shape!=(clean.shape[0],):
        raise ValueError('投影应为[角度,探测器]，每角度对应一个偏移值')
    angles=np.broadcast_to(np.arange(clean.shape[0],dtype=np.float32)[:,None],clean.shape)
    detectors=np.arange(clean.shape[1],dtype=np.float32)[None,:]-shifts[:,None]
    return map_coordinates(clean,[angles,detectors],order=1,mode='nearest',prefilter=False)


def noisy_line_integral(clean, dose, i0=150000.0, electronic_variance=10.0,
                        count_floor=1.0, rng=None):
    """p→光子计数→泊松＋电子高斯→负对数；计数下限用于负对数稳定。"""
    if dose <= 0 or i0 <= 0 or count_floor <= 0 or electronic_variance < 0:
        raise ValueError("剂量、光子数、计数下限须为正；电子方差须非负")
    rng = np.random.default_rng() if rng is None else rng
    expected = (i0*dose)*np.exp(-np.maximum(np.asarray(clean, dtype=np.float64), 0))
    counts = rng.poisson(expected).astype(np.float64)
    if electronic_variance:
        counts += rng.normal(0, math.sqrt(electronic_variance), clean.shape)
    floor_fraction = float(np.mean(counts < count_floor))
    noisy = -np.log(np.maximum(counts, count_floor)/(i0*dose))
    return noisy.astype(np.float32), floor_fraction


class AstraProjector:
    """同一CUDA实例复用FP/FBP缓冲；每次执行前清零。"""

    def __init__(self, geometry, gpu_index=0):
        import astra
        self.astra = astra
        self.data_ids, self.algorithm_ids = [], []
        angles = np.linspace(0, 2*np.pi, geometry.angles, endpoint=False).astype(np.float32)
        projection = astra.create_proj_geom("fanflat", geometry.detector_spacing_mm,
            geometry.detector_count, angles,
            geometry.source_detector_distance_mm-geometry.object_detector_distance_mm,
            geometry.object_detector_distance_mm)
        half = geometry.fov_mm/2
        volume = astra.create_vol_geom(geometry.size, geometry.size, -half, half, -half, half)
        self.volume_id = astra.data2d.create("-vol", volume)
        self.projection_id = astra.data2d.create("-sino", projection)
        self.data_ids.extend((self.volume_id, self.projection_id))
        for kind in ("FP_CUDA", "FBP_CUDA"):
            config = astra.astra_dict(kind)
            config["ProjectionDataId"] = self.projection_id
            config["VolumeDataId" if kind == "FP_CUDA" else "ReconstructionDataId"] = self.volume_id
            config["option"] = {"GPUindex": gpu_index}
            if kind == "FBP_CUDA":
                config["option"]["FilterType"] = geometry.filter_type
            self.algorithm_ids.append(astra.algorithm.create(config))

    def project(self, attenuation):
        self.astra.data2d.store(self.volume_id, np.ascontiguousarray(attenuation, dtype=np.float32))
        self.astra.data2d.store(self.projection_id, 0)
        self.astra.algorithm.run(self.algorithm_ids[0])
        return self.astra.data2d.get(self.projection_id)

    def reconstruct(self, projection):
        self.astra.data2d.store(self.projection_id, np.ascontiguousarray(projection, dtype=np.float32))
        self.astra.data2d.store(self.volume_id, 0)
        self.astra.algorithm.run(self.algorithm_ids[1])
        return self.astra.data2d.get(self.volume_id)

    def close(self):
        for identifier in self.algorithm_ids:
            self.astra.algorithm.delete(identifier)
        for identifier in self.data_ids:
            self.astra.data2d.delete(identifier)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def simulate_slice(x, doses, projector, patient, z, seed=3407, i0=150000.0,
                   electronic_variance=10.0, count_floor=1.0, mu_water=0.0192,
                   projection_hu_clip=(-1000, 3072), input_base="x"):
    """返回r及各剂量图；x+n和r+n共享同一份投影域噪声实现。

    n=FBP(p_noisy-p)·1000/mu；r=FBP(p)·1000/mu−1000。
    不在图像域重新采样高斯噪声，不把加噪后的完整重建误称为x+n。
    """
    if input_base not in {"x", "r"}:
        raise ValueError("input_base应为x或r")
    attenuation = (np.clip(x, *projection_hu_clip)/1000+1)*mu_water
    clean = projector.project(attenuation)
    scale = 1000/mu_water
    r = np.asarray(projector.reconstruct(clean)*scale-1000, dtype=np.float32)
    images, floors = [], []
    for dose in doses:
        rng = np.random.default_rng(sample_seed(seed, patient, z, dose))
        noisy, floor = noisy_line_integral(clean, dose, i0, electronic_variance, count_floor, rng)
        noise = np.asarray(projector.reconstruct(noisy-clean)*scale, dtype=np.float32)
        base = x if input_base == "x" else r
        images.append(np.asarray(base+noise, dtype=np.float32))
        floors.append(floor)
    return r, images, floors
