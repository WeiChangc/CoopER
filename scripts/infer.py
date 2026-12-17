"""从 [Z,H,W] HU 体积构造三邻层输入，逐中心层保存恢复后的 HU。"""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.io import normalize_hu
from tools.runtime import load_model, predict_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", default="CoopER")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("输入与输出须使用不同文件名")
    low = np.load(args.input, mmap_mode="r")
    if low.ndim != 3 or len(low) == 0:
        parser.error("输入应为非空的 [Z,H,W] HU 数组")
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    model, _ = load_model(args.checkpoint, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    output = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=low.shape)
    for z in range(len(low)):
        context = low[[max(z-1, 0), z, min(z+1, len(low)-1)]]
        output[z] = predict_batch(model, normalize_hu(context)[None], args.device)[0]
    del output
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
