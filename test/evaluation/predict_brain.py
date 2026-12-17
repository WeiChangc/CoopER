"""在固定 CQ500 十例、四剂量双实现上导出冻结模型的全卷结果。"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.io import normalize_hu, read_json, write_json, write_csv
from tools.runtime import load_model
from tools.evaluation import predict_models

OUT = Path("outputs/paper/CQ500_predictions")
COHORT = read_json("data/manifests/mechanism_cq500.json")["CQ500"]
MODELS = ("cooper",)


def groups(low_fluence=False):
    if low_fluence:
        for draw in (1, 2):
            src = Path(f"data/processed/CQ500_low_fluence/realization_{draw:02d}/193")
            yield "193", draw, 1, src, OUT/"low_fluence"/"193"/f"draw{draw}_dose1"
        return
    for record in COHORT["selected"]:
        p = record["patient"]
        for source in COHORT["sources"]:
            src = Path(source["root"])/p
            draw = source["realization"]
            for state in COHORT["states"]:
                yield p, draw, state, src, OUT/p/f"draw{draw}_dose{state}"


def mem(folder, name, shape):
    return np.lib.format.open_memmap(folder/f"{name}.npy",mode="w+",dtype=np.float32,shape=shape)


@torch.inference_mode()
def run(label, low_fluence=False):
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    cfg = read_json("configs/evaluation/cooper.json")
    model, _ = load_model(cfg["models"]["CoopER"], "cuda")
    info = dict(step=model.checkpoint_step, checkpoint=model.checkpoint_path)
    model.requires_grad_(False)
    cache=[]
    def capture(module,args):
        cache[:]=[(1+module.beta*v.tanh())[0].cpu().numpy() for v in args[1]]
    model.decoder.register_forward_pre_hook(capture)
    for p,draw,state,src,base in groups(low_fluence):
        dest=base/label
        if (dest/"complete.json").exists():
            continue
        dest.mkdir(parents=True,exist_ok=True)
        low=np.load(src/f"dose_{state:02d}_hu.npy",mmap_mode="r")
        x=np.load(src/"reference_hu.npy",mmap_mode="r")
        r=np.load(src/"fbp_reference_hu.npy",mmap_mode="r")
        pred=mem(dest,"prediction_hu",x.shape)
        diff=mem(base,"input_minus_reference_hu",x.shape)
        maps=[mem(dest,f"gain_s{l}",(len(x),3,256>>l,256>>l)) for l in range(3)]
        rows=[]
        for z in range(len(x)):
            ctx=normalize_hu(low[[max(0,z-1),z,min(z+1,len(x)-1)]])
            pred[z]=predict_models({label:model},ctx[None],"cuda",cfg,"CQ500",p,draw,state,[z])[label][0]
            diff[z]=low[z].astype(np.float32)-x[z]
            n=low[z].astype(np.float64)-r[z]
            d=low[z].astype(np.float64)-x[z]
            rows.append(dict(z=z,added_var_hu2=n.var(),added_mean_hu=n.mean(),
                             paired_var_hu2=d.var(),paired_mean_hu=d.mean()))
            for m,v in zip(maps,cache,strict=True):
                m[z]=v
        pred.flush()
        diff.flush()
        for m in maps:
            m.flush()
        write_csv(base/"noise.csv",rows)
        write_json(dest/"complete.json",dict(patient=p,draw=draw,state=state,slices=len(x),model=label,weights=info))
        print(label,p,draw,state,len(x),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    parser.add_argument("--low-fluence", action="store_true")
    args = parser.parse_args()
    for name in args.models:
        run(name, args.low_fluence)
