"""在既定十例上评价冻结的消融模型，复用正式版存档及相同的逐图计分。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from predict_chest_external import OUT, evaluate
import numpy as np
import pandas as pd
import torch
from tools.io import read_json
from tools.runtime import load_model


DEST = Path("outputs/paper/Mayo2020_cooper_ablations")
MODELS = {"NoBT": "no_bt", "O2Bn": "o2_bottleneck",
          "NoStat": "no_stem", "MSEOnly": "mse_only"}
METRICS = ["psnr_db", "ssim", "rmse_hu", "hfen_pct"]


def summarize(patients):
    rows = []
    inputs = []
    for patient in patients:
        reference = pd.read_csv(OUT / patient / "cooper/slices.csv").set_index("z")
        inputs.append(reference["input_psnr_db"].mean())
        for name in ["CoopER", *MODELS]:
            frame = reference if name == "CoopER" else pd.read_csv(
                DEST / patient / name / "slices.csv").set_index("z")
            pd.testing.assert_index_equal(reference.index, frame.index)
            rows.append(frame[METRICS].assign(patient=patient, model=name).reset_index())
    slices = pd.concat(rows, ignore_index=True)
    slices.to_csv(DEST / "per_slice.csv", index=False)
    cases = slices.groupby(["patient", "model"], sort=False)[METRICS].mean()
    cases.to_csv(DEST / "per_patient.csv")
    summary = cases.groupby("model", sort=False).agg(["mean", "std"])
    summary.columns = summary.columns.map("_".join)
    summary.to_csv(DEST / "summary.csv")
    paired = cases.xs("CoopER", level="model").reindex(
        cases.index, level="patient") - cases
    paired.to_csv(DEST / "cooper_minus_ablation.csv")
    psnr = cases.psnr_db.unstack("model").loc[patients]
    draws = np.random.default_rng(3407).integers(len(patients), size=(10000, len(patients)))
    comparisons = []
    for name in MODELS:
        difference = psnr.CoopER - psnr[name]
        low, high = np.quantile(difference.to_numpy()[draws].mean(axis=1), [.025, .975])
        comparisons.append(dict(model=name, mean_delta_db=difference.mean(),
                                ci_low_db=low, ci_high_db=high, cooper_wins=(difference > 0).sum(),
                                model_gain_vs_input_db=(psnr[name] - inputs).mean()))
    pd.DataFrame(comparisons).to_csv(DEST / "paired_psnr.csv", index=False)
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    source = dict(read_json("data/manifests/evaluation.json")["Mayo2020"]["sources"][0])
    patients = source.pop("patients")
    source.pop("realization")
    archived = read_json(OUT / "cohort.json")
    assert patients == archived["main"] and source == archived["source"]
    for name, suffix in MODELS.items():
        checkpoint = f"outputs/training/cooper_{suffix}/best.pt"
        model, _ = load_model(checkpoint, "cuda")
        config = {"seed": 3407, "test": {"per_image_random_seed": True}, "models": {name: checkpoint}}
        for patient in patients:
            evaluate(patient, source, model, {"id": name, "result_name": name}, config, DEST)
        del model
    summarize(patients)