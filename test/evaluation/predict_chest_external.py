"""在官方配对胸部数据上保存逐层预测、输入差图与 CoopER 原生增益。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dataset import CTVolume
from tools.evaluation import predict_models
from tools.io import read_json, write_csv, write_json
from tools.metrics import paired_metrics
from tools.runtime import load_model

OUT = Path("outputs/paper/Mayo2020_predictions")
IDS = ("cooper",)
EXTRA = "C030"


def array(folder, name, shape):
    return np.lib.format.open_memmap(folder / (name + ".npy"), mode="w+", dtype=np.float32, shape=shape)


def score(z, prediction, reference, low=None):
    row = dict(z=z, **paired_metrics(prediction, reference))
    if low is not None:
        delta = low.astype(np.float64) - reference
        row.update(noise_mean_hu=delta.mean(), noise_var_hu2=delta.var(),
                   **{"input_" + k: v for k, v in paired_metrics(low, reference).items()})
    return row


@torch.inference_mode()
def evaluate(patient, source, model, entry, config, output=OUT):
    key = entry["id"]
    folder = output / patient / key
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        return
    with CTVolume(patient=patient, **source) as v, ThreadPoolExecutor(max_workers=4) as pool:
        n, h, w = v.shape
        prediction = array(folder, "prediction_hu", v.shape)
        rows, queue, maps, captured = [], deque(), [], []
        handle = None
        if key == "cooper":
            noise = array(folder.parent, "input_minus_reference_hu", v.shape)
            for level in range(3):
                factor = 2 ** (level+1)
                maps.append(array(folder, f"gain_s{level}", (n, 3, h//factor, w//factor)))

            def read_gains(module, args):
                # 与原生 WSED 相同的公式，直接读取本次解码器前向收到的三个尺度。
                captured[:] = [(1 + module.beta * t.tanh())[0].cpu().numpy() for t in args[1]]

            handle = model.decoder.register_forward_pre_hook(read_gains)
        try:
            for z in v.center_indices:
                target = v.reference(z)
                pred = predict_models({key: model}, v.context(z, 1)[None], "cuda", config,
                                      "Mayo2020", patient, 1, 1, [z])[key][0]
                prediction[z] = pred
                low = None
                if maps:
                    low = v.raw(z, 1)
                    noise[z] = low.astype(np.float32) - target.astype(np.float32)
                    for dest, gain in zip(maps, captured, strict=True):
                        dest[z] = gain
                queue.append(pool.submit(score, z, pred, target, low))
                if len(queue) >= 12:
                    rows.append(queue.popleft().result())
            rows.extend(f.result() for f in queue)
        finally:
            if handle is not None:
                handle.remove()
        prediction.flush()
        for dest in maps:
            dest.flush()
        if maps:
            noise.flush()
        write_csv(folder / "slices.csv", rows)
        write_json(folder / "complete.json", dict(patient=patient, model=key, slices=n,
                   checkpoint=config["models"][entry["result_name"]], step=model.checkpoint_step))
        print(f"{key} {patient} {n} 层完成", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=IDS, default=list(IDS))
    parser.add_argument("--include-c030", action="store_true")
    args = parser.parse_args()
    supplement = [EXTRA] if args.include_c030 else []
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    source = dict(read_json("data/manifests/evaluation.json")["Mayo2020"]["sources"][0])
    patients = source.pop("patients")
    source.pop("realization")
    entries = read_json("configs/evaluation/model_entries.json")["models"]
    write_json(OUT / "cohort.json", dict(main=patients, supplement=supplement, source=source,
               models=list(IDS), gain_channels=["LL","LH_HL","HH"], window_hu=[-1024,3072]))
    for key in args.models:
        entry = next(e for e in entries if e["id"] == key)
        config = read_json(f"configs/evaluation/{entry['evaluation']}.json")
        model, _ = load_model(config["models"][entry["result_name"]], "cuda")
        for patient in [*patients, *supplement]:
            evaluate(patient, source, model, entry, config)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
