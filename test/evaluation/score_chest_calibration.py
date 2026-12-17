"""在校准评价窗内比较 C030 的输入、冻结预测及单切片校准结果。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from calibrate_chest_intra import ARCHIVE, GROUPS, OUT
from tools.io import read_json
from tools.metrics import calibration_metrics


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    center = read_json(OUT / "settings.json")["center"]
    patient = Path(read_json(ARCHIVE / "cohort.json")["source"]["root"]) / "C030"
    target = np.load(patient / "full_hu.npy", mmap_mode="r")
    paths = {"input": patient / "low_hu.npy", "frozen": ARCHIVE / "C030/cooper/prediction_hu.npy"}
    paths.update({name: OUT / name / "prediction_hu.npy" for name in GROUPS})
    rows = []
    for name, path in paths.items():
        volume = np.load(path, mmap_mode="r")
        for z, reference in enumerate(target):
            if abs(z - center) > 2:
                rows.append((name, z, *calibration_metrics(volume[z], reference)))
    frame = pd.DataFrame(rows, columns=["model", "z", "psnr_db", "ssim", "rmse_01"])
    dest = OUT / "calibration_window"
    dest.mkdir(exist_ok=True)
    frame.to_csv(dest / "per_slice.csv", index=False)
    frame.groupby("model")[["psnr_db","ssim","rmse_01"]].mean().to_csv(dest / "summary.csv")


if __name__ == "__main__":
    main()