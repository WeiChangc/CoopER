"""从一次已存档的真实前向生成可拆分排版的三切片与特征立方体 PNG。"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.io import normalize_hu, read_json


ROOT = Path("outputs/paper/CoopER_forward_L506_z268_d25")
OUT = ROOT / "layout_png"


def colorize(values, style):
    norm = Normalize(*style["range"], clip=True)
    return Image.fromarray(plt.get_cmap(style["cmap"])(norm(values), bytes=True))


def cube(volume, style):
    """正面显示第 0 通道。上面和右面分别沿 y=0 和 x=W−1 取全部通道。"""
    channels, height, width = volume.shape
    side = 860
    dx = round(side * channels / width * .87)
    dy = round(side * channels / height * .55)
    margin = 5
    front = (margin, dy + margin)
    right = (front[0] + side, front[1])
    back = (margin + dx, margin)
    corner = (right[0] + dx, margin)
    canvas = Image.new("RGBA", (side + dx + 2 * margin, side + dy + 2 * margin))
    draw = ImageDraw.Draw(canvas)

    def face(values, a, b, c):
        # a、b、c 对应纹理左上、右上、左下；逆仿射映射保留通道和图像轴的顺序。
        texture = colorize(values, style)
        anchors = np.array([[*p, 1] for p in (a, b, c)], float)
        coords = [[0, 0], [texture.width, 0], [0, texture.height]]
        affine = np.linalg.solve(anchors, coords).T.ravel()
        warped = texture.transform(canvas.size, Image.Transform.AFFINE, affine,
                                   resample=Image.Resampling.NEAREST)
        canvas.alpha_composite(warped)
        far = tuple(np.add(b, c) - a)
        draw.line([a, b, far, c, a], fill=(60, 70, 78, 230), width=2)

    face(volume[::-1, 0, :], back, corner, front)
    face(volume[:, :, -1].T, right, corner, (right[0], right[1] + side))
    face(volume[0], front, right, (front[0], front[1] + side))
    return canvas


def fan(planes):
    """按通道顺序往右上方拉开，同一平面始终对应一张真实单图。"""
    side = 580
    dx, dy = (300, 87) if len(planes) == 3 else (160, 54)
    n = len(planes)
    canvas = Image.new("RGBA", (side + (n-1)*dx + 8, side + (n-1)*dy + 8))
    draw = ImageDraw.Draw(canvas)
    for idx in reversed(range(n)):
        x, y = 4 + idx*dx, 4 + (n-1-idx)*dy
        canvas.alpha_composite(planes[idx].resize((side, side), Image.Resampling.NEAREST), (x, y))
        draw.rectangle((x, y, x+side-1, y+side-1), outline=(71, 85, 97, 255), width=2)
    return canvas


def main():
    meta = read_json(ROOT / "settings.json")
    styles = meta["panels"]
    OUT.mkdir(exist_ok=True)
    flat = OUT / "planes"
    flat.mkdir(exist_ok=True)
    with np.load(ROOT / "forward.npz") as data:
        hu = data["input_hu"]
        model_input = normalize_hu(hu)
        np.save(OUT / "model_input_normalized.npy", model_input[None])
        plane_sets = {}
        plane_sets["input_3slice"] = []
        for z, layer in zip(meta["context_z"], hu, strict=True):
            plane = colorize(layer, styles["input"])
            plane.save(flat / f"input_z{z}.png")
            plane_sets["input_3slice"].append(plane)
        for field, name in (("stem_native", "stem_7"), ("stem_pooled", "stem_7_pooled"),
                            ("gain1", "gain_3")):
            plane_sets[name] = []
            for i, layer in enumerate(data[field]):
                key = f"gain_{meta['bands'][i]}" if field == "gain1" else f"stem_{i+1}"
                plane = colorize(layer, styles[key])
                plane.save(flat / (("pooled_" if field == "stem_pooled" else "") + key + ".png"))
                plane_sets[name].append(plane)
        for name, planes in plane_sets.items():
            fan(planes).save(OUT / f"{name}.png")
        for name in ("O1", "A1", "R1"):
            volume = data[name]
            cube(volume, styles[name]).save(OUT / f"{name}_cube.png")
            folder = flat / name
            folder.mkdir(exist_ok=True)
            for i, layer in enumerate(volume):
                colorize(layer, styles[name]).save(folder / f"ch{i:02}.png")
        colorize(data["output_hu"], styles["input"]).save(flat / "output_z268.png")

    examples = [("input_3slice", "Input   ·   3 adjacent slices"),
                ("stem_7", "Stem   ·   7 native hints"),
                ("gain_3", "WSED   ·   3 subband gains"),
                ("O1_cube", "O₁   ·   observation"),
                ("A1_cube", "A₁   ·   structure"),
                ("R1_cube", "R₁   ·   residual")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for ax, (name, label) in zip(axes.flat, examples, strict=True):
        with Image.open(OUT / f"{name}.png") as img:
            ax.imshow(img)
        ax.set_title(label, loc="left", fontsize=12)
        ax.set_axis_off()
    fig.savefig(OUT / "overview.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
