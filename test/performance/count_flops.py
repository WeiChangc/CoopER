"""复用论文计时样本，按实际执行的算子统计单张中心层的前向计算量。"""
import csv
import importlib
import math
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.io import read_json, write_csv, write_json
from tools.evaluation_data import iter_volumes
from tools.runtime import load_model
from tools.evaluation import predict_models

ROOT=Path("outputs/paper/L506_restoration")
OUT=ROOT/"flops"


class Count(TorchDispatchMode):
    """卷积和矩阵乘法每次实数乘加计两次；FFT 单列为理论估算。"""
    def __init__(self):
        super().__init__()
        self.ops=Counter()
        self.cost=Counter()

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out=func(*args,**(kwargs or {}))
        name=func._schema.name.split("::")[-1]
        self.ops[name]+=1
        if name in ("convolution","_convolution","cudnn_convolution","conv1d","conv2d","conv3d",
                    "conv_transpose1d","conv_transpose2d","conv_transpose3d"):
            x,w=args[:2]
            transpose=name.startswith("conv_transpose") or (name in ("convolution","_convolution") and args[6])
            elements=x.numel() if transpose else out.numel()
            self.cost["conv"]+=2*elements*w.shape[1]*math.prod(w.shape[2:])
        elif name in ("mm","matmul","linear","bmm","addmm","baddbmm","mv","dot"):
            a=args[1] if name in ("addmm","baddbmm") else args[0]
            self.cost["matmul"]+=2*out.numel()*a.shape[-1]
        elif name=="einsum":
            equation,operands=args[:2]
            lhs,rhs=equation.replace(" ","").split("->")
            left,right=lhs.split(",")
            sizes=dict(zip(left,operands[0].shape))
            contracted=(set(left)&set(right))-set(rhs)
            self.cost["matmul"]+=2*out.numel()*math.prod(sizes[d] for d in contracted)
        elif (name.startswith("_scaled_dot_product") or name=="scaled_dot_product_attention") and "backward" not in name:
            q,k,v=args[:3]
            self.cost["attention"]+=2*math.prod(q.shape[:-1])*k.shape[-2]*(q.shape[-1]+v.shape[-1])
        elif name=="_native_multi_head_attention":
            q,k,v=args[:3]
            batch,ql,c=q.shape
            kl=k.shape[1]
            self.cost["attention"]+=2*batch*((2*ql+2*kl)*c*c+2*ql*kl*c)
        elif name.startswith("_fft_") or name in ("fft_fft2","fft_ifft2","fft_rfft2","fft_irfft2"):
            real=name in ("_fft_c2r","_fft_r2c","fft_rfft2","fft_irfft2")
            shape=out.shape if name in ("_fft_c2r","fft_irfft2") else args[0].shape
            dims=args[1] if name.startswith("_fft_") else args[2] if len(args)>2 else (-2,-1)
            n=math.prod(shape[d] for d in dims)
            self.cost["fft_est"]+=(2.5 if real else 5)*math.prod(shape)*math.log2(n)
        return out


def record(name,details,ops):
    OUT.mkdir(parents=True,exist_ok=True)
    write_csv(OUT/f"{name}.csv",details)
    write_json(OUT/f"{name}_ops.json",dict(ops))
    v=np.array([d["gflops"] for d in details])
    assert min(d["conv"] for d in details)>0
    print(name,len(v),v.mean(),v.min(),v.max(),flush=True)


def row(state,z,counter):
    costs={k:counter.cost[k]/1e9 for k in ("conv","matmul","attention","fft_est","scan_est")}
    return dict(state=state,z=z,**costs,gflops=sum(costs.values()))


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    entries=read_json(ROOT/"settings.json")["models"]
    manifest=read_json("data/manifests/evaluation.json")
    for vol,draw in iter_volumes(manifest,"L506"):
        for e in entries:
            name=e["id"]
            cfg=e["evaluation_config"]
            net,_=load_model(cfg["models"][e["result_name"]],"cuda")
            assert net.checkpoint_step==e["step"]
            ops=Counter()
            res=[]
            with (ROOT/"timing"/f"{name}_samples.csv").open(encoding="utf-8-sig") as f:
                for sample in csv.DictReader(f):
                    state,z=int(sample["state"]),int(sample["z"])
                    inp=vol.context(z,state)[None]
                    counter=Count()
                    with counter:
                        pred=predict_models({name:net},inp,"cuda",cfg,"L506",vol.patient,draw,state,[z])[name]
                    assert pred.shape==(1,512,512) and np.isfinite(pred).all()
                    res.append(row(state,z,counter))
                    ops.update(counter.ops)
            record(name,res,ops)
            del net


if __name__=="__main__":
    run()
