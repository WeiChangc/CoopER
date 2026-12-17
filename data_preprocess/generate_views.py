"""为三档剂量的机制实验提取均匀中心层及其真实邻层，复用仿真时保存的参考和 FBP。"""
import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.io import read_json, write_json

def sampling_indices(total,slices):
    """保存选定中心层及真实相邻层的并集，明确映射，禁止把抽样层当连续层。"""
    if total<1 or slices<1:
        raise ValueError('原卷及抽样中心数须为正')
    centers=np.unique(np.rint(np.linspace(0,total-1,min(slices,total))).astype(int)).tolist()
    neighbors=[[max(0,z-1),z,min(total-1,z+1)] for z in centers]
    stored=sorted(set(z for row in neighbors for z in row));lookup={z:i for i,z in enumerate(stored)}
    return {'original_slices':total,'center_z':centers,'stored_z':stored,
            'center_indices':[lookup[z] for z in centers],
            'context_indices':[[lookup[z] for z in row] for row in neighbors]}


def prepare(config):
    for cohort in config["cohorts"]:
        src = Path(cohort["root"])
        dest = Path(config["output_root"]) / cohort["name"]
        write_json(dest / "meta.json", {"generation": {**config["projection"], "i0": cohort["i0"]}})
        for patient in cohort["patients"]:
            folder = src / patient
            out = dest / patient
            out.mkdir(parents=True, exist_ok=True)
            reference = np.load(folder / "reference_hu.npy", mmap_mode="r")
            base_path = Path(cohort.get("fbp_root", src)) / patient / "fbp_reference_hu.npy"
            fbp = np.load(base_path, mmap_mode="r")
            if fbp.shape != reference.shape:
                raise ValueError("FBP 与原图尺寸必须一致")
            sample = sampling_indices(len(reference), config["slices"])
            for name, volume in (("reference_hu", reference), ("fbp_reference_hu", fbp)):
                np.save(out / (name + ".npy"), volume[sample["stored_z"]])
            write_json(out / "sampling.json", sample)
            write_json(out / "patient.json", read_json(folder / "patient.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/preprocess/independent_views.json")
    prepare(read_json(parser.parse_args().config))
