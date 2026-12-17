"""统一CT卷与多视图patch数据集；来源差异只在文件布局映射处处理。"""
import numpy as np
import torch
from torch.utils.data import Dataset

from tools.io import normalize_hu, read_geometry, read_json, resolve_path


class CTVolume:
    """读取仿真卷和官方配对卷；在未截断的 HU 域切换观测基底。"""

    def __init__(self, root, patient, format="simulation", input_base=None,
                 stored_base=None, fbp_root=None, zero_view=None, target="x"):
        self.root, self.patient = resolve_path(root), str(patient)
        folder = self.root/self.patient
        self.meta = read_json(self.root/"meta.json") if (self.root/"meta.json").exists() else {}
        self.format, self.target = format, target
        self.geometry = {}
        self.fbp = None
        self.arrays = {}
        if format == "simulation":
            self.conditions = self.meta["conditions"]
            self.arrays = {int(c["id"]): np.load(folder/c["file"], mmap_mode="r") for c in self.conditions}
            # 部分整卷缓存的conditions只登记加噪剂量，参考卷仍单独存在。
            self.full = self.arrays[0] if 0 in self.arrays else np.load(folder/"reference_hu.npy", mmap_mode="r")
            self.arrays[0] = self.full
            self.stored_base = stored_base or self.meta.get("stored_base", "r" if
                self.meta.get("input_reconstruction") == "matched_fbp" else "x")
            self.input_base = input_base or self.stored_base
            self.zero_view = zero_view or self.input_base
            fbp_path = (resolve_path(fbp_root)/self.patient if fbp_root else folder)/"fbp_reference_hu.npy"
            if fbp_path.exists():
                self.fbp = np.load(fbp_path, mmap_mode="r")
            self.geometry = read_geometry(folder, self.meta, self.patient)
        elif format == "official":
            if any(v == "r" for v in (input_base, stored_base, zero_view)):
                raise ValueError("官方配对卷没有可直接切换的FBP基底")
            low_name = "low_hu.npy"
            self.full = np.load(folder/"full_hu.npy", mmap_mode="r")
            self.arrays = {0: self.full, 1: np.load(folder/low_name, mmap_mode="r")}
            self.conditions = [{"id": 0, "name": "ndct"}, {"id": 1, "name": "official_ld"}]
            self.stored_base = self.input_base = self.zero_view = "x"
            if (folder/"patient.json").exists():
                self.geometry = read_json(folder/"patient.json")["geometry"]
        else:
            raise ValueError(f"未知卷格式：{format}")
        self.shape = self.full.shape
        self.center_indices = list(range(self.shape[0]))
        self.original_z = np.arange(self.shape[0])
        if len(self.shape) != 3 or any(a.shape != self.shape for a in self.arrays.values()):
            raise ValueError("输入和参考必须为同形[Z,H,W]体积")
        if self.fbp is not None and self.fbp.shape != self.shape:
            raise ValueError("FBP参考与输入体积形状不一致")
        bases = (self.input_base, self.stored_base, self.zero_view, target)
        if any(v not in {"x", "r"} for v in bases):
            raise ValueError("基底、零视图和恢复目标均应为x或r")
        if self.fbp is None and (target == "r" or self.zero_view == "r" or self.input_base != self.stored_base):
            raise ValueError("该输入/目标需要fbp_reference_hu.npy或fbp_root")

    def raw(self, z, state, window=(slice(None), slice(None))):
        if state == 0:
            return np.asarray((self.full if self.zero_view == "x" else self.fbp)[z][window])
        noisy = np.asarray(self.arrays[state][z][window])
        if self.input_base == self.stored_base:
            return noisy
        old = self.full if self.stored_base == "x" else self.fbp
        new = self.full if self.input_base == "x" else self.fbp
        return (np.asarray(new[z][window], dtype=np.float64)+(noisy.astype(np.float64)-old[z][window])).astype(np.float32)

    def context_hu(self, z, state, window=(slice(None), slice(None))):
        neighbors = (max(0, z - 1), z, min(self.shape[0] - 1, z + 1))
        return np.stack([self.raw(i, state, window) for i in neighbors])

    def context(self, z, state):
        return normalize_hu(self.context_hu(z, state))

    def reference(self, z):
        return np.asarray((self.full if self.target == "x" else self.fbp)[z])

    def close(self):
        for array in [*self.arrays.values(), self.fbp]:
            if array is not None:
                array._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class CTPatchDataset(Dataset):
    """一个类处理所有来源；每个样本的各视图共享位置、裁剪、旋转和翻转。

    sources是来源配置列表，每项包含root/patients/format及可选基底参数。
    同一患者的相邻层始终来自同一剂量，不把NDCT邻层混入低剂量上下文。
    """

    def __init__(self, sources, states=(0, 3, 2, 1), views=4, crop_size=128,
                 training=True, seed=3407, sampling="all", limit_rows=0,
                 position_sampling="replacement"):
        self.states, self.views = tuple(states), views
        self.crop_size, self.training, self.seed = crop_size, training, seed
        self.sampling, self.volumes, self.rows = sampling, [], []
        self.position_sampling = position_sampling
        if position_sampling not in {"replacement", "shuffle"}:
            raise ValueError("位置采样须为replacement或shuffle")
        if views > len(states) or (sampling == "all" and views != len(states)):
            raise ValueError("视图数与采样状态数不匹配")
        if crop_size < 32 or crop_size % 8:
            raise ValueError("裁剪边长须为不小于32的8倍数")
        for source in sources:
            options = {k: v for k, v in source.items() if k not in {"patients", "centers_per_patient"}}
            for patient in source["patients"]:
                volume = CTVolume(patient=patient, **options)
                if min(volume.shape[-2:]) < crop_size:
                    raise ValueError("裁剪尺寸超过输入尺寸")
                for state in states:
                    if state not in volume.arrays:
                        raise ValueError(f"{patient}中不存在视图{state}")
                centers=volume.center_indices[:limit_rows] if limit_rows else volume.center_indices
                count = source.get("centers_per_patient")
                if count is not None:
                    if not 1 <= count <= len(centers):
                        raise ValueError(f"{patient}的中心层采样数超出可用范围")
                    # 每个等宽层段取中点，仍由原卷读取中心和真实相邻层。
                    centers = [centers[(2*i+1)*len(centers)//(2*count)] for i in range(count)]
                self.rows.extend((len(self.volumes),z) for z in centers)
                self.volumes.append(volume)

    def __len__(self):
        return len(self.rows)*(1 if self.training else len(self.states))

    def __getitem__(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, index]))
        if self.training:
            # 无放回模式由采样器传入“轮号×位置数＋位置”；增强随轮号变化。
            # 旧模式仍按原随机流有放回抽取，避免改变已有实验的采样语义。
            position = index % len(self.rows) if self.position_sampling == "shuffle" else int(rng.integers(len(self.rows)))
            states = list(self.states) if self.sampling == "all" else rng.choice(self.states, self.views, replace=False).tolist()
        else:
            if index >= len(self):
                raise IndexError(index)
            position, view = divmod(index, len(self.states))
            states = [self.states[view]]
        patient, z = self.rows[position]
        volume = self.volumes[patient]
        _, h, w = volume.shape
        size = self.crop_size
        top = int(rng.integers(h-size+1)) if self.training else (h-size)//2
        left = int(rng.integers(w-size+1)) if self.training else (w-size)//2
        window = (slice(top, top+size), slice(left, left+size))
        arrays = {"context": np.stack([volume.context_hu(z, s, window) for s in states]),
                  "clean": np.asarray(volume.full[z][window])[None],
                  "target": volume.reference(z)[window][None]}
        arrays = {k: normalize_hu(v) for k, v in arrays.items()}
        if self.training:
            rotations, flip = int(rng.integers(4)), bool(rng.integers(2))
            for key, value in arrays.items():
                value = np.rot90(value, rotations, (-2, -1))
                arrays[key] = value[..., ::-1] if flip else value
        return {**{k: torch.from_numpy(v.copy()) for k, v in arrays.items()},
                "states": torch.tensor(states), "patient": volume.patient, "row": z}

    def close(self):
        for volume in self.volumes:
            volume.close()
