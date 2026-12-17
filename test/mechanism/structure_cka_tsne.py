"""L506 和 CQ500 同协议三剂量视图的结构 CKA 与三尺度残差嵌入。"""
import argparse
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd


DEST = Path("outputs/mechanism/cross_view_structure/three_dose_two_draw/cka_tsne")
SEED = 3407


def collect(patient, dest, retrieval_only=False, checkpoint=None):
    import torch
    from dose_realizations import COHORTS, DATA, DOSES, ROOT, blocks
    from tools.io import normalize_hu, read_json
    from tools.mechanism.interventions import encode
    from tools.mechanism.perception import select_rois
    from tools.runtime import load_model, seed_everything

    seed_everything(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    src = Path(COHORTS[patient]) / patient
    combined = checkpoint is not None
    model, _ = load_model(checkpoint or "CoopER", "cuda")
    sample = read_json(src / "sampling.json")
    base = np.load(src / "fbp_reference_hu.npy", mmap_mode="r")
    reference = np.load(src / "reference_hu.npy", mmap_mode="r")
    noise = np.load(DATA / patient / "delta_hu.npy", mmap_mode="r")
    pairs, points, retrieval = [], [], []
    descriptors = [[] for _ in range(3)]
    with torch.inference_mode():
        for center, ctx, z in zip(sample["center_indices"], sample["context_indices"], sample["center_z"]):
            rois = select_rois(reference[center], size=64, count=4, min_fraction=.99)
            if not rois:
                continue
            positions, norms, location_vectors = {}, {}, {}
            for i, dose in enumerate(DOSES):
                for draw in (1, 2):
                    added = noise[i, draw-1, ctx]
                    frame = encode(model, torch.from_numpy(normalize_hu(base[ctx] + added))[None].cuda())
                    tiles = blocks(frame.features[2], rois, 4)
                    if retrieval_only or combined:
                        # 先编码整图，再读出每块的原生网格，在块内逐通道去空间均值。
                        assert tiles.shape[-2:] == (16, 16)
                        grid = tiles.flatten(2).transpose(1, 2)
                        grid = grid - grid.mean(1, keepdim=True)
                        lengths = grid.norm(dim=2, keepdim=True)
                        location_vectors[dose, draw] = (grid / lengths.clamp_min(1e-8), lengths.squeeze(2) > 1e-8)
                        if retrieval_only:
                            continue
                    # 合并该层全部入选区域，再对每个通道沿所有位置中心化。
                    a = tiles.permute(0, 2, 3, 1).reshape(-1, tiles.shape[1]).double()
                    a -= a.mean(0)
                    positions[dose, draw] = a
                    norms[dose, draw] = torch.linalg.norm(a.T @ a)
                    if combined:
                        continue
                    for level in range(3):
                        o = blocks(frame.observations[level], rois, 2**level)
                        structure = blocks(frame.features[level], rois, 2**level)
                        r = (o - structure).double()
                        sd, mu = torch.std_mean(r, dim=(-1, -2), unbiased=False)
                        descriptors[level].append(torch.cat((mu, sd), dim=1).float().cpu().numpy())
                    for roi in rois:
                        y, x = roi["y"], roi["x"]
                        var_n = added[1, y:y+64, x:x+64].var(dtype=np.float64)
                        points.append(dict(z=z, y=y, x=x, dose=dose, draw=draw, var_n=var_n))
            for high, d1, d2 in product((25, 50), (1, 2), (1, 2)):
                if not retrieval_only:
                    x, y = positions[10, d1], positions[high, d2]
                    cka = (x.T @ y).square().sum() / (norms[10, d1] * norms[high, d2])
                    pairs.append(dict(z=z, n_positions=len(x), dose1=10, dose2=high,
                                      draw1=d1, draw2=d2, cka=cka.item()))
                if retrieval_only or combined:
                    keys = ((10, d1), (high, d2))
                    for query, gallery in (keys, keys[::-1]):
                        q, q_valid = location_vectors[query]
                        g, g_valid = location_vectors[gallery]
                        scores = (q @ g.transpose(1, 2)).masked_fill(~g_valid[:, None, :], -torch.inf)
                        valid = q_valid & g_valid
                        hits = (scores.argmax(-1) == torch.arange(256, device=q.device)) & valid
                        counts = torch.stack([hits.sum(1), valid.sum(1), g_valid.sum(1)], dim=1).tolist()
                        for roi, (correct, total, candidates) in zip(rois, counts):
                            retrieval.append(dict(z=z, y=roi["y"], x=roi["x"], dose2=high,
                                                  query=query[0], draw_q=query[1], gallery=gallery[0],
                                                  draw_g=gallery[1], correct=correct, valid=total,
                                                  candidates=candidates))
    if retrieval_only or combined:
        rows = pd.DataFrame(retrieval)
        coordinates = ["z", "y", "x"]
        reference_dir = (DEST if patient == "L506" else DEST / patient) if combined else dest
        archived = pd.read_csv(reference_dir / "points.csv")[coordinates].drop_duplicates()
        assert rows[coordinates].drop_duplicates().sort_values(coordinates).reset_index(drop=True).equals(
            archived.sort_values(coordinates).reset_index(drop=True))
        rows["top1"] = rows.correct / rows.valid
        rows.to_csv(dest / "retrieval_pairs.csv", index=False)
        per_slice = rows.groupby(["z", "dose2"], as_index=False).top1.mean()
        per_slice.to_csv(dest / "retrieval_slices.csv", index=False)
        summary = per_slice.groupby("dose2").top1.agg(["count", "mean", "std", "min", "max"])
        summary.to_csv(dest / "retrieval_summary.csv")
        print(patient, summary, flush=True)
        if retrieval_only:
            return
    records = pd.DataFrame(pairs)
    records.to_csv(dest / "cka_pairs.csv", index=False)
    slices = records.groupby(["z", "dose2"], as_index=False).cka.mean()
    slices.to_csv(dest / "cka_slices.csv", index=False)
    summary = slices.groupby("dose2").cka.agg(["count", "mean", "std", "min", "max"])
    summary.to_csv(dest / "cka_summary.csv")
    if combined:
        return model.checkpoint_step
    pd.DataFrame(points).to_csv(dest / "points.csv", index=False)
    np.savez_compressed(dest / "descriptors.npz", **{
        f"R{l}": np.concatenate(items) for l, items in enumerate(descriptors)})
    print(summary, flush=True)


def ablations():
    """按论文的 L506 协议，同一次前向读出两项结构指标。"""
    dest = Path("outputs/paper/L506_cooper_ablations")
    train = Path("outputs/training")
    prefix = "cooper"
    runs = {"CoopER": train / "CoopER"}
    for name, suffix in (("NoBT", "no_bt"), ("O2Bn", "o2_bottleneck"),
                         ("NoStat", "no_stem"), ("MSEOnly", "mse_only")):
        runs[name] = train / f"{prefix}_{suffix}"
    tables = []
    for name, folder in runs.items():
        directory = dest / "A2" / name
        directory.mkdir(parents=True, exist_ok=True)
        print(f"开始测量 {name}", flush=True)
        checkpoint = folder / "best.pt"
        step = collect("L506", directory, checkpoint=str(checkpoint))
        cka = pd.read_csv(directory / "cka_slices.csv")
        top = pd.read_csv(directory / "retrieval_slices.csv")
        table = cka.merge(top, on=["z", "dose2"], validate="one_to_one")
        tables.append(table.assign(model=name, step=step, checkpoint=str(checkpoint)))
    slices = pd.concat(tables, ignore_index=True)
    slices.to_csv(dest / "a2_slices.csv", index=False)
    summary = slices.groupby(["model", "step", "dose2"], sort=False)[["cka", "top1"]].agg(["mean", "std"])
    summary.columns = summary.columns.map("_".join)
    summary.to_csv(dest / "a2_summary.csv")
    print(summary.to_string(), flush=True)


def embed(dest):
    from sklearn.manifold import TSNE
    from sklearn.metrics import pairwise_distances
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    points = pd.read_csv(dest / "points.csv")
    neighbors = []
    # 各层独立拟合，剂量、位置、实现编号和噪声方差均不进入降维输入。
    with np.load(dest / "descriptors.npz") as arrays, threadpool_limits(limits=1):
        for level in range(3):
            values = StandardScaler().fit_transform(arrays[f"R{level}"])
            # 在绘图前的描述子中检查每个点最接近哪一次采样，排除自身。
            distances = pairwise_distances(values.astype(np.float64))
            np.fill_diagonal(distances, np.inf)
            nearest = distances.argmin(axis=1)
            keys = ["z", "y", "x", "dose"]
            paired = (points[keys].to_numpy() == points[keys].to_numpy()[nearest]).all(axis=1)
            neighbors.append(pd.DataFrame(dict(level=level, point=np.arange(len(points)),
                                               nearest=nearest, same_roi_dose=paired)))
            coords = TSNE(perplexity=30, max_iter=1000, random_state=SEED, init="pca",
                          learning_rate="auto", n_jobs=1).fit_transform(values)
            points[[f"R{level}_x", f"R{level}_y"]] = coords
    points.to_csv(dest / "embedding.csv", index=False)
    pd.concat(neighbors, ignore_index=True).to_csv(dest / "nearest.csv", index=False)



def plot(patient, dest, levels=(1, 2)):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    points = pd.read_csv(dest / "embedding.csv").sample(frac=1, random_state=SEED)
    colors = {10: "#c45c37", 25: "#318383", 50: "#5d60a5"}
    fig = plt.figure(figsize=(7.2, 3.0 * len(levels) + .65), layout="constrained")
    grid = fig.add_gridspec(len(levels) + 1, 2, height_ratios=[1] * len(levels) + [.06])
    # 每个病例共用一条物理色标，保留两层之间的可比性。
    norm = LogNorm(vmin=points.var_n.min(), vmax=points.var_n.max())
    for row, level in enumerate(levels):
        xs, ys = points[f"R{level}_x"], points[f"R{level}_y"]
        for column, label in enumerate(("Nominal dose", "Added noise variance")):
            ax = fig.add_subplot(grid[row, column])
            if column == 0:
                ax.scatter(xs, ys, c=points.dose.map(colors), s=6, alpha=.85, linewidths=0)
            else:
                dots = ax.scatter(xs, ys, c=points.var_n, norm=norm, cmap="viridis",
                                  s=6, alpha=.85, linewidths=0)
            ax.set(aspect="equal")
            ax.set_axis_off()
            ax.set_title(f"R{level}   |   {label}", loc="left", fontsize=10)
    legend = fig.add_subplot(grid[-1, 0])
    legend.set_axis_off()
    legend.legend(handles=[Line2D([], [], linestyle="", marker="o", color=c, label=f"{d}%")
                           for d, c in colors.items()], loc="center", ncol=3, frameon=False,
                  columnspacing=1.1, handletextpad=.2)
    cb = fig.colorbar(dots, cax=fig.add_subplot(grid[-1, 1]), orientation="horizontal")
    ticks = [v for v in (10, 30, 100, 300, 1000, 3000, 10000, 30000)
             if norm.vmin <= v <= norm.vmax]
    cb.set_ticks(ticks, labels=[f"{v:,}" for v in ticks])
    cb.set_label("Local variance (HU², log scale)", fontsize=9)
    title = patient if patient == "L506" else f"CQ500-{patient}"
    fig.suptitle(f"{title}   |   Local residual descriptors", fontsize=13)
    name = "_".join(f"R{level}" for level in levels)
    for suffix in ("png", "pdf"):
        fig.savefig(dest / f"{name}_tsne.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "retrieve", "embed", "plot", "ablations"))
    parser.add_argument("--patients", nargs="+", choices=("L506","149","323"), default=["L506"])
    args = parser.parse_args()
    if args.phase == "ablations":
        ablations()
        raise SystemExit
    for patient in args.patients:
        dest = DEST if patient == "L506" else DEST / patient
        dest.mkdir(parents=True, exist_ok=True)
        if args.phase in ("collect", "retrieve"):
            collect(patient, dest, retrieval_only=args.phase == "retrieve")
        elif args.phase == "embed":
            embed(dest)
            if patient == "L506":
                plot(patient, dest, levels=(1,))
            plot(patient, dest)
        else:
            plot(patient, dest)
