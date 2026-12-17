"""用临时合成体积检查四视图训练、保存选模、配对评分和无参考推理。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.io import read_json, write_json


def run(*args):
    subprocess.run([sys.executable, "-B", "-X", "utf8", *map(str, args)], cwd=ROOT, check=True)


def check(tmp, device):
    folder = tmp / "sim" / "phantom"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(7)
    clean = rng.normal(10, 200, (3, 64, 64)).astype("float32")
    conditions = []
    for state, dose in enumerate([None, .05, .25, .4]):
        name = f"dose_{state:02d}_hu.npy" if state else "reference_hu.npy"
        values = clean + rng.normal(0, 15, clean.shape).astype("float32") if state else clean
        np.save(folder / name, values)
        conditions.append(dict(id=state, name=name, file=name, dose_fraction=dose))
    np.save(folder / "fbp_reference_hu.npy", clean+1)
    write_json(folder / "patient.json", {"geometry": {"pixel_spacing_mm": [1, 1]}})
    write_json(folder.parent / "meta.json", {"conditions": conditions})
    source = dict(root=str(folder.parent), patients=["phantom"], format="simulation",
                  stored_base="x", input_base="r", zero_view="r", target="x")
    cfg = read_json(ROOT / "configs/training/cooper.json")
    cfg["data"].update(train=[source], validation=[source], crop_size=64)
    cfg["training"]["batch_size"] = 1
    cfg["loss"].update(warmup_steps=0, ramp_steps=0)
    write_json(tmp / "train.json", cfg)
    trained = tmp / "trained"
    run("scripts/train.py", "--config", tmp / "train.json", "--output", trained,
        "--stop-after", 1, "--device", device)
    log = json.loads((trained / "train.jsonl").read_text(encoding="utf-8"))
    assert np.isfinite(log["total"]) and log["view_pairs_l2"] == 6
    cfg = read_json(ROOT / "configs/evaluation/cooper.json")
    cfg.update(output=str(tmp / "evaluation"), manifest=str(tmp / "manifest.json"),
               models={"CoopER": str(trained / "best.pt")})
    cfg["test"]["device"] = device
    write_json(tmp / "eval.json", cfg)
    write_json(tmp / "manifest.json", {"L506": {"sources": [source], "states": [1]}})
    run("test/evaluation/evaluate.py", "--config", tmp / "eval.json", "--dataset", "L506")
    assert read_json(tmp / "evaluation/L506/results.json")["metric_records"] == 6
    run("scripts/infer.py", "--checkpoint", trained / "best.pt", "--input", folder / "dose_01_hu.npy",
        "--output", tmp / "prediction.npy", "--device", device)
    prediction = np.load(tmp / "prediction.npy")
    assert prediction.shape == clean.shape and np.isfinite(prediction).all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    with TemporaryDirectory(dir=ROOT) as temp:
        check(Path(temp), parser.parse_args().device)
