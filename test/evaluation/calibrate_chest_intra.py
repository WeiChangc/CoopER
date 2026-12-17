"""C030 单中心层配对校准，固定训练预算后在其余层逐层计分。"""
import argparse
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dataset import CTVolume
from tools.io import normalize_hu, read_json, write_csv, write_json
from tools.metrics import paired_metrics
from tools.runtime import load_model, predict_batch, seed_everything


ARCHIVE = Path("outputs/paper/Mayo2020_predictions")
OUT = Path("outputs/adaptation/CoopER_C030_single_slice")
GROUPS = ("beta_only", "dge_fixed", "dge_beta")
METRICS = ("psnr_db", "ssim", "rmse_hu", "hfen_pct")


def setup(group, checkpoint):
    """尺度顺序为浅、中、深。替换 WSED 的第三个实参，保留其余原始前向。"""
    model, _ = load_model(checkpoint, "cuda")
    model.requires_grad_(False)
    trainable = []
    if group != "beta_only":
        for level in range(3):
            branch = getattr(model.encoder, f"deg{level}")
            branch.requires_grad_(True)
            branch.statistics.requires_grad_(False)
            trainable.extend(p for p in branch.parameters() if p.requires_grad)
    groups = [{"params": trainable, "lr": 1e-4}] if trainable else []
    if group != "dge_fixed":
        model.register_parameter("beta_offset", nn.Parameter(torch.zeros(3, device="cuda")))
        groups.append({"params": [model.beta_offset], "lr": .02})
        for level in range(3):
            def use_beta(module, args, level=level):
                return (*args[:2], (model.beta_offset[level] - math.log(4)).sigmoid())
            getattr(model.decoder, f"WSED{level}").register_forward_pre_hook(use_beta)
    return model, groups


def betas(model):
    if hasattr(model, "beta_offset"):
        return (model.beta_offset.detach() - math.log(4)).sigmoid().tolist()
    return [model.decoder.beta] * 3


def adapt(model, groups, context, target, steps, dest):
    optimizer = torch.optim.AdamW(groups, weight_decay=0)
    initial = [group["lr"] for group in optimizer.param_groups]
    parameters = [p for group in groups for p in group["params"]]
    logs = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step in range(steps):
        scale = .05 + .95 * (1 + math.cos(math.pi * step / (steps-1))) / 2
        for group, lr in zip(optimizer.param_groups, initial):
            group["lr"] = lr * scale
        optimizer.zero_grad(set_to_none=True)
        prediction, _ = model(context)
        loss = nn.functional.mse_loss(prediction, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        logs.append(dict(step=step+1, mse_before_update=loss.item(),
                         **dict(zip(("beta0", "beta1", "beta2"), betas(model)))))
    torch.cuda.synchronize()
    cost = dict(seconds=time.perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                trainable=sum(p.numel() for p in parameters), betas=betas(model), steps=steps)
    write_json(dest/"cost.json", cost)
    write_csv(dest/"train.csv", logs)
    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
               dest/"adapter.pt")
    return cost


@torch.inference_mode()
def evaluate(model, volume, center, dest):
    """保存全卷预测；适应层只作可视化，在汇总时排除。"""
    out = np.lib.format.open_memmap(dest/"prediction_hu.npy", mode="w+", dtype="float32", shape=volume.shape)
    gains = []
    def record(level):
        def capture(module, args):
            gain = 1 + args[2] * args[1].tanh()
            means = gain.mean(dim=(0, 2, 3))
            outside = ((gain < .8) | (gain > 1.2)).float().mean(dim=(0, 2, 3))
            gains.append((level, torch.stack((means, outside)).tolist()))
        return capture
    hooks = [getattr(model.decoder, f"WSED{i}").register_forward_pre_hook(record(i)) for i in range(3)]
    rows, gain_rows, queue = [], [], deque()
    def score(z, pred, ref):
        return dict(z=z, **paired_metrics(pred, ref))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for z in volume.center_indices:
            pred = predict_batch(model, volume.context(z, 1)[None], "cuda")[0]
            out[z] = pred
            for level, (means, outside) in gains:
                for band, mean, frac in zip(("LL", "LH_HL", "HH"), means, outside):
                    gain_rows.append(dict(z=z, scale=level, band=band, mean=mean, outside=frac))
            gains.clear()
            queue.append(pool.submit(score, z, pred, volume.reference(z)))
            if len(queue) >= 8:
                rows.append(queue.popleft().result())
        rows.extend(q.result() for q in queue)
    for h in hooks:
        h.remove()
    out.flush()
    write_csv(dest/"scores.csv", rows)
    write_csv(dest/"gains.csv", gain_rows)
    return pd.DataFrame(rows).set_index("z")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("退火至少需要两步")
    seed_everything(3407)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    source = read_json(ARCHIVE/"cohort.json")["source"]
    checkpoint = read_json(ARCHIVE/"C030/cooper/complete.json")["checkpoint"]
    frozen = pd.read_csv(ARCHIVE/"C030/cooper/slices.csv").set_index("z")
    scores = {"input": frozen[[f"input_{k}" for k in METRICS]].set_axis(METRICS, axis=1),
              "frozen": frozen[list(METRICS)]}
    with CTVolume(patient="C030", **source) as volume:
        center = volume.shape[0]//2
        context = torch.from_numpy(volume.context(center, 1)[None]).cuda()
        target = torch.from_numpy(normalize_hu(volume.reference(center))[None, None]).cuda()
        params = dict(patient="C030", source=source, checkpoint=checkpoint, seed=3407,
                      center=center, steps=args.steps, lr_dge=1e-4, lr_beta=.02, lr_floor=.05,
                      betas_initial=[.2]*3, support_input=[center-1, center, center+1],
                      official_pair=True, main_test="abs(z-center)>2", batch=1, size=512)
        write_json(args.out/"settings.json", params)
        archived = np.load(ARCHIVE/"C030/cooper/prediction_hu.npy", mmap_mode="r")
        for group in GROUPS:
            dest = args.out/group
            dest.mkdir(exist_ok=True)
            model, groups = setup(group, checkpoint)
            initial = predict_batch(model, volume.context(center, 1)[None], "cuda")[0]
            np.testing.assert_allclose(initial, archived[center], atol=.02, rtol=0)
            cost = adapt(model, groups, context, target, args.steps, dest)
            print(group, cost, flush=True)
            scores[group] = evaluate(model, volume, center, dest)
            del model, groups
            torch.cuda.empty_cache()
        summaries = []
        for group, table in scores.items():
            assert table.index.equals(frozen.index)
            for label, gap in (("disjoint", 2), ("all_other", 0)):
                subset = table.loc[abs(table.index-center)>gap, list(METRICS)]
                baseline = scores["frozen"].loc[subset.index]
                summaries.append(dict(group=group, cohort=label, slices=len(subset), **subset.mean().to_dict(),
                                      delta_psnr=(subset.psnr_db-baseline.psnr_db).mean(),
                                      improved_slices=int((subset.psnr_db>baseline.psnr_db).sum())))
        write_csv(args.out/"summary.csv", summaries)
        print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
