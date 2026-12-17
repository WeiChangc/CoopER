"""训练指定的 CoopER 消融，测试 L506，并与存档结果配对出表。"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs/paper/L506_cooper_ablations"
RECOVERY = {
    "CoopER": ("CoopER", "CoopER"),
    "NoBT": ("CoopER_NoBT_L506", "Spectral-Residual-NoBT"),
    "O2Bn": ("cooper_o2_bottleneck_L506", "Spectral-Residual-O2-Bottleneck"),
    "NoStat": ("CoopER_NoStat_L506", "Spectral-Residual-NoStat"),
    "MSEOnly": ("CoopER_MSEOnly_L506", "Spectral-Residual-MSEOnly"),
}
METRICS = ["psnr_db", "ssim", "rmse_hu", "hfen_pct"]


def recovery_tables():
    """逐图配对；分组先在每个位置按剂量等权，再按切片汇总。"""
    frames = []
    pair_keys = ["patient", "realization", "state", "z", "dose_fraction", "dose_role"]
    for name, (folder, method) in RECOVERY.items():
        path = ROOT / "outputs/evaluation" / folder / "L506/per_slice.csv"
        if name != "CoopER" and not path.exists():
            continue
        frame = pd.read_csv(path).set_index(["kind", *pair_keys]).loc[method].sort_index()
        if name == "CoopER":
            reference = frame
        pd.testing.assert_index_equal(reference.index, frame.index)
        frames.append(frame.assign(model=name).reset_index())
    slices = pd.concat(frames, ignore_index=True)
    slices["dose_group"] = slices["dose_role"].map(
        lambda role: "seen" if role == "seen_dose_new_patient" else "unseen")
    groups = [slices.assign(dose_group="all"), slices]
    positioned = pd.concat(groups).groupby(["model", "dose_group", "z"])[METRICS].mean()
    overall = positioned.groupby(["model", "dose_group"])[METRICS].agg(["mean", "std"])
    overall.columns = overall.columns.map("_".join)
    dose = slices.groupby(["model", "dose_fraction"])[METRICS].agg(["mean", "std"])
    dose.columns = dose.columns.map("_".join)
    for name, frame in (("recovery", overall), ("by_dose", dose)):
        for metric in METRICS:
            key = f"{metric}_mean"
            group = frame.index.get_level_values(1)
            frame[f"{metric}_delta"] = frame[key] - group.map(frame.loc["CoopER", key])
        frame.to_csv(REPORT_DIR / f"{name}.csv")
    print(overall.xs("all", level="dose_group").round(6).to_string(), flush=True)


def call(*arguments):
    subprocess.run([sys.executable, "-X", "utf8", *map(str, arguments)], cwd=ROOT, check=True)


def run(variant):
    name = "cooper_" + variant.replace("-", "_")
    train_dir = ROOT / "outputs/training" / name
    last = train_dir / "last.pt"
    final_validation = train_dir / "validation_192000.json"
    if not final_validation.exists() or not last.exists():
        resume = ["--resume", last] if last.exists() else []
        call("scripts/train.py", "--config", f"configs/training/controls/{name}.json", "--output", train_dir, *resume)
    if not final_validation.exists():
        raise RuntimeError(f"{variant} 尚未完成全预算训练")
    evaluation = f"{name}_l506"
    call("test/evaluation/evaluate.py", "--config", f"configs/evaluation/{evaluation}.json", "--dataset", "L506", "--resume")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "report"))
    parser.add_argument("--variant", choices=("no-bt", "o2-bottleneck", "no-stem", "mse-only"), default="no-stem")
    args = parser.parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if args.phase == "run":
        run(args.variant)
    recovery_tables()


if __name__ == "__main__":
    main()
