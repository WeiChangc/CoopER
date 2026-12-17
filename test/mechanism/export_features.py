"""导出论文正式版在 L506 一个固定视图上的统计提示、中层特征和实际增益。"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.io import denormalize_hu, normalize_hu, read_json, write_json
from tools.runtime import load_model
from tools.tensors import local_observation_statistics, STATISTIC_NAMES


DEST = Path("outputs/paper/CoopER_forward_L506_z268_d25")
DATA = Path("data/processed/cross_dose_views/L506")
CHECKPOINT = "outputs/training/CoopER/best.pt"
BANDS = ("LL", "LH_HL", "HH")


@torch.inference_mode()
def capture():
    settings = read_json(DATA / "settings.json")
    source = Path(settings["source"])
    sampling = read_json(source / "sampling.json")
    index = sampling["center_z"].index(268)
    ctx = sampling["context_indices"][index]
    dose = settings["doses_percent"].index(25)
    base = np.load(source / "fbp_reference_hu.npy", mmap_mode="r")
    noise = np.load(DATA / "delta_hu.npy", mmap_mode="r")
    hu = base[ctx] + noise[dose, 0, ctx]
    image = torch.from_numpy(normalize_hu(hu))[None].cuda()
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    model, _ = load_model(CHECKPOINT, "cuda")
    adapter = model.encoder.stem_adapter
    values = {}

    def record_stem(module, args):
        values["stem_pooled"] = args[0][:, 3:]

    def record_dge(module, args):
        values["O1"], values["A1"] = args[:2]

    def record_projection(module, args):
        values["R1"] = args[0]

    def record_wsed(module, args):
        _, logits, beta = args
        values["logits1"] = logits
        values["gain1"] = 1 + beta * logits.tanh()

    handles = [module.register_forward_pre_hook(hook) for module, hook in (
        (adapter.input, record_stem), (model.encoder.deg1, record_dge),
        (model.encoder.deg1.observation_projection, record_projection),
        (model.decoder.WSED1, record_wsed))]
    try:
        prediction, aux = model(image)
    finally:
        for handle in handles:
            handle.remove()
    # 以同一输入复算固定算子，逐点核对池化结果及前向中实际进入投影的差分。
    hints = local_observation_statistics(image, adapter.window, adapter.amplitude_scale)
    pooled = torch.nn.functional.avg_pool2d(hints, adapter.sensor_stride)
    torch.testing.assert_close(pooled, values["stem_pooled"], rtol=0, atol=0)
    torch.testing.assert_close(values["O1"] - values["A1"], values["R1"], rtol=0, atol=0)
    torch.testing.assert_close(values["gain1"].mean(), aux["expert_diagnostics"][1]["gain_mean"])
    values["stem_native"] = hints
    arrays = {name: tensor[0].cpu().numpy() for name, tensor in values.items()}
    arrays["input_hu"] = hu
    arrays["output_hu"] = denormalize_hu(prediction[0, 0].cpu().numpy())
    meta = dict(checkpoint=CHECKPOINT, step=model.checkpoint_step, patient="L506",
                source=str(source), noise_file=str(DATA / "delta_hu.npy"), dose_percent=25,
                draw=1, context_z=[sampling["stored_z"][i] for i in ctx],
                stem_names=list(STATISTIC_NAMES), stem_window=adapter.window,
                stem_scale=adapter.amplitude_scale, pool_stride=adapter.sensor_stride,
                bands=BANDS, beta=model.decoder.beta, display_channel_zero_based=0)
    return arrays, meta


def render(arrays, meta):
    images = DEST / "panels"
    images.mkdir(parents=True, exist_ok=True)
    meta["panels"] = {}

    def sheet(name, panels, columns):
        fig, axes = plt.subplots(2, columns, figsize=(columns * 2.85, 6.45), layout="constrained")
        for ax, (key, title, value, cmap, low, high) in zip(axes.flat, panels, strict=True):
            norm = Normalize(low, high, clip=True)
            pixels = plt.get_cmap(cmap)(norm(value), bytes=True)[:, :, :3]
            Image.fromarray(pixels).save(images / f"{key}.png")
            im = ax.imshow(value, cmap=cmap, norm=norm, interpolation="nearest")
            if key in ("stem_5", "stem_6") and value.min() == value.max():
                ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                           color="0.75", fill=False, linewidth=1))
                title += f"  (all {value.min():.0f})"
            ax.set_title(title, fontsize=11, loc="left")
            ax.set_axis_off()
            cb = fig.colorbar(im, ax=ax, location="bottom", shrink=.82, pad=.025, aspect=32)
            ticks = [low, (low + high) / 2, high] if key.startswith("gain") or low < 0 < high else [low, high]
            cb.set_ticks(ticks, labels=[f"{v:.3g}" for v in ticks])
            cb.ax.tick_params(length=2, labelsize=8)
            meta["panels"][key] = dict(range=[float(low), float(high)], cmap=cmap,
                                       min=float(value.min()), mean=float(value.mean()), max=float(value.max()))
        for ext in ("png", "pdf"):
            fig.savefig(DEST / f"{name}.{ext}", dpi=180)
        plt.close(fig)

    hints = arrays["stem_native"]
    stem = [("input", "Input CT (HU)", arrays["input_hu"][1], "gray", -160, 240)]
    titles = ["Local mean", "High-pass RMS", "Inter-slice difference", "Smoothed gradient",
              "Previous-slice flag", "Next-slice flag", "Boundary fraction"]
    for i, (value, title) in enumerate(zip(hints, titles)):
        # 均值仍为归一化单位，用软组织窗显示；三个幅值为模型实际使用的对数压缩值。
        lo = (-160 - 1024) / 2048 if i == 0 else 0
        hi = (240 - 1024) / 2048 if i == 0 else np.percentile(value, 99) if i <= 3 else 1
        stem.append((f"stem_{i+1}", title, value, "gray" if i in (0, 4, 5) else "viridis", lo, hi))
    sheet("stem_hints", stem, 4)
    for i, (_, _, _, cmap, lo, hi) in enumerate(stem[1:]):
        pooled = arrays["stem_pooled"][i]
        pixels = plt.get_cmap(cmap)(Normalize(lo, hi, clip=True)(pooled), bytes=True)
        Image.fromarray(pixels[:, :, :3]).save(images / f"pooled_stem_{i+1}.png")
    pixels = plt.get_cmap("gray")(Normalize(-160, 240, clip=True)(arrays["output_hu"]), bytes=True)
    Image.fromarray(pixels[:, :, :3]).save(images / "output.png")
    keys = ["O1", "A1", "R1"]
    # 三张真实单通道图共用零点与色阶，避免逐图拉伸掩盖残差的幅度。
    lim = np.percentile(np.abs(np.stack([arrays[k][0] for k in keys])), 99)
    middle = [(k, f"{k}  |  channel 0", arrays[k][0], "RdBu_r", -lim, lim) for k in keys]
    for band, value in zip(BANDS, arrays["gain1"]):
        middle.append((f"gain_{band}", f"Gain  |  {band.replace('_','/')}",
                       value, "RdBu_r", 1-meta["beta"], 1+meta["beta"]))
    sheet("middle_features_and_gains", middle, 3)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    arrays, meta = capture()
    np.savez_compressed(DEST / "forward.npz", **arrays)
    meta["shapes"] = {k: list(a.shape) for k, a in arrays.items()}
    render(arrays, meta)
    write_json(DEST / "settings.json", meta)
