"""论文三档剂量双实现实验，复用投影几何和原始邻层，单独保存新增随机采样。"""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.io import normalize_hu, read_json, write_json
from tools.projection import AstraProjector, ProjectionGeometry, noisy_line_integral, realization_rng
COHORTS = {"L506":"data/processed/independent_views_v1/Mayo_L506", **{p:"data/processed/independent_views_v1/CQ500" for p in ("149","323")}}
DOSES = (10, 25, 50)
SEED = 20261122
ROOT = Path("outputs/mechanism/cross_view_structure")
OUT = ROOT / "three_dose_two_draw"
DATA = Path("data/processed/cross_dose_views")
def generate(patient):
    """在原序列坐标中采样；相邻中心共用的切片始终引用同一实现。"""
    root = Path(COHORTS[patient])
    folder = root / patient
    settings = read_json(root / "meta.json")["generation"]
    sample = read_json(folder / "sampling.json")
    geometry = read_json(folder / "patient.json")["projection"]
    source = np.load(folder / "reference_hu.npy", mmap_mode="r")
    path = DATA / patient / "delta_hu.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    delta = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(3, 2, *source.shape))
    mu = settings["mu_water"]
    with AstraProjector(ProjectionGeometry(**geometry), 0) as projector:
        for k, z in enumerate(sample["stored_z"]):
            clean = projector.project((np.clip(source[k], *settings["projection_hu_clip"]) / 1000 + 1) * mu)
            for d, q in enumerate(DOSES):
                for v in (0, 1):
                    rng = realization_rng(SEED, "III_E_pair", patient, z, q / 100, v)
                    noisy, _ = noisy_line_integral(
                        clean,
                        q / 100,
                        settings["i0"],
                        settings["electronic_variance"],
                        settings["count_floor"],
                        rng,
                    )
                    delta[d, v, k] = projector.reconstruct(noisy - clean) * (1000 / mu)
    del delta
    temp.replace(path)
    write_json(
        path.parent / "settings.json",
        dict(
            seed=SEED,
            namespace="III_E_pair",
            doses_percent=DOSES,
            draws=[1, 2],
            source=str(folder),
            projection=geometry,
            i0=settings["i0"],
            physics={
                k: settings[k]
                for k in ("electronic_variance", "count_floor", "mu_water", "projection_hu_clip")
            },
            stored_z=sample["stored_z"],
        ),
    )
    print("已生成", patient, flush=True)


def blocks(feature, rois, stride):
    items = []
    for roi in rois:
        y, x, n = (roi[k] // stride for k in ("y", "x", "size"))
        items.append(feature[0, :, y : y + n, x : x + n])
    return torch.stack(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--patients", nargs="+", choices=list(COHORTS), default=list(COHORTS))
    for patient in parser.parse_args().patients:
        generate(patient)
