"""比较不同源域监督下的单切片校准。校准和评分分别复用正式模型的流程。"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch

from calibrate_brain import DEST as ORIGINAL, SUPPORT, adapt, cases, context, setup
from tools.metrics import calibration_metrics
from tools.io import normalize_hu, read_json, write_json
from tools.runtime import load_model, predict_batch, seed_everything


OUT = Path("outputs/adaptation/CQ500_one_slice_supervision_controls")
CHECKPOINTS = {
    "NoBT": "outputs/training/cooper_no_bt/best.pt",
    "MSEOnly": "outputs/training/cooper_mse_only/best.pt",
}


def calibrate(name, checkpoint):
    seed_everything(3407)
    model, groups = setup("dge_beta", checkpoint)
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "adapter.pt").exists():
        model.load_state_dict(torch.load(dest / "adapter.pt", weights_only=True), strict=False)
    else:
        p, draw, src, _ = next(cases())
        low = np.load(src / "dose_02_hu.npy", mmap_mode="r")
        reference = np.load(src / "reference_hu.npy", mmap_mode="r")
        z = len(low) // 2
        assert (p, draw, z) == (SUPPORT, 1, 128)
        inputs = torch.from_numpy(context(low, z)).cuda()
        target = torch.from_numpy(normalize_hu(reference[z])[None, None]).cuda()
        settings = read_json(ORIGINAL / "settings.json")
        settings.update(checkpoint=checkpoint, checkpoint_step=model.checkpoint_step)
        write_json(dest / "settings.json", settings)
        cost = adapt(model, groups, inputs, target, 1000, dest)
        print(name, "calibrated", cost, flush=True)
    return model.requires_grad_(False)


def infer():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    for name, checkpoint in CHECKPOINTS.items():
        for stage in ("adapted", "frozen"):
            model = calibrate(name, checkpoint) if stage == "adapted" else load_model(checkpoint, "cuda")[0]
            for p, draw, src, _ in cases():
                if p == SUPPORT:
                    continue
                path = OUT / name / stage / p / f"draw{draw}.npy"
                if path.exists():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                low = np.load(src / "dose_02_hu.npy", mmap_mode="r")
                tmp = path.with_suffix(".tmp")
                vol = np.lib.format.open_memmap(tmp, mode="w+", dtype="float32", shape=low.shape)
                for z in range(len(low)):
                    vol[z] = predict_batch(model, context(low, z), "cuda")[0]
                del vol
                tmp.replace(path)
                print(name, stage, p, draw, len(low), flush=True)
            del model


@torch.inference_mode()
def score_all(selected=None):
    keys = ["patient", "draw", "z"]
    metrics = ["psnr_db", "ssim", "rmse_01"]
    original = pd.read_csv(ORIGINAL / "per_slice.csv", dtype={"patient": str})
    original = original[original.patient.ne(SUPPORT) & original.model.isin(["cooper", "adapted"])]
    original = original.rename(columns={"model": "stage"}).replace({"stage": {"cooper": "frozen"}})
    pieces = [original.assign(model="CoopER")[keys + ["model", "stage"] + metrics]]
    expected = original[original.stage.eq("frozen")].set_index(keys).sort_index().index
    for name in CHECKPOINTS:
        if selected and name != selected:
            continue
        for stage in ("adapted", "frozen"):
            cache = OUT / name / stage / "per_slice.csv"
            if cache.is_file():
                df = pd.read_csv(cache, dtype={"patient": str})
                assert df.set_index(keys).sort_index().index.equals(expected)
                pieces.append(df)
                continue
            rows = []
            for p, draw, src, _ in cases():
                if p == SUPPORT:
                    continue
                vol = np.load(OUT / name / stage / p / f"draw{draw}.npy")
                ref = np.load(src / "reference_hu.npy")
                for z in range(len(ref)):
                    rows.append((p, draw, z, name, stage, *calibration_metrics(vol[z], ref[z])))
            df = pd.DataFrame(rows, columns=pieces[0].columns)
            assert df.set_index(keys).sort_index().index.equals(expected)
            assert np.isfinite(df[metrics]).all().all()
            df.to_csv(cache.with_suffix(".tmp"), index=False)
            cache.with_suffix(".tmp").replace(cache)
            pieces.append(df)
            print("scored", name, stage, flush=True)
    if selected:
        return
    frame = pd.concat(pieces, ignore_index=True)
    frame.to_csv(OUT / "per_slice.csv", index=False)
    paired = frame.groupby(["model", "patient", "stage"])[metrics].mean().unstack("stage")
    paired.columns = ["_".join(key) for key in paired.columns]
    for metric in metrics:
        paired[metric + "_gain"] = paired[metric + "_adapted"] - paired[metric + "_frozen"]
    paired.to_csv(OUT / "per_patient.csv")
    summary = paired.groupby(level="model").agg(["mean", "std"])
    summary.to_csv(OUT / "summary.csv")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["infer", "score"])
    parser.add_argument("--model", choices=list(CHECKPOINTS), help="仅预计算指定组的评分")
    args = parser.parse_args()
    if args.phase == "infer":
        infer()
    else:
        score_all(args.model)