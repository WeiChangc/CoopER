"""按原三剂量双实现逐层导出 L506 原生增益、单带置一及全带置一结果。"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from dose_realizations import COHORTS, DATA, DOSES, OUT, ROOT
from tools.io import normalize_hu, read_json, write_json
from tools.mechanism.interventions import gains
from tools.runtime import load_model, seed_everything

DEST = OUT / "L506_qualitative_gain_export"
BANDS = ("LL","LH_HL","HH")


def save_pair(path, array, low, high):
    """保留浮点读数；可读灰度图使用全试验统一的线性显示范围。"""
    np.save(path.with_suffix(".npy"),array)
    pixels = np.rint((np.clip(array,low,high)-low)*(255/(high-low))).astype(np.uint8)
    Image.fromarray(pixels).save(path.with_suffix(".png"))


def preview():
    """沿用事先在参考图上选定的腹部区域，三剂量共用腹窗和差图色标。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(3,5,figsize=(10.5,6.4),layout="constrained")
    roi=np.s_[175:319,125:269]
    for i,dose in enumerate(DOSES):
        folder=DEST/"z257"/f"dose{dose}"/"draw1"
        native=np.load(folder/"native.npy")[roi]
        axes[i,0].imshow(native,cmap="gray",vmin=-160,vmax=240)
        axes[i,0].set_ylabel(f"{dose}% dose")
        for j,key in enumerate((*BANDS,"all"),1):
            alt=np.load(folder/f"unit_{key}.npy")[roi]
            diff=axes[i,j].imshow(alt-native,cmap="RdBu_r",vmin=-8,vmax=8)
    for ax in axes.flat:
        ax.set(xticks=[],yticks=[])
    for ax,label in zip(axes[0],("Native","LL = 1","LH/HL = 1","HH = 1","All = 1")):
        ax.set_title(label)
    fig.colorbar(diff,ax=axes[:,1:],shrink=.7,ticks=[-8,0,8],label="Change from native (HU)")
    fig.suptitle("L506, slice 257, draw 1  |  Matched region after full-image inference")
    fig.savefig(DEST/"qualitative_z257.png",dpi=180)
    plt.close(fig)


@torch.inference_mode()
def run():
    source=Path(COHORTS["L506"])/"L506"
    sample=read_json(source/"sampling.json")
    r=np.load(source/"fbp_reference_hu.npy",mmap_mode="r")
    x=np.load(source/"reference_hu.npy",mmap_mode="r")
    delta=np.load(DATA/"L506/delta_hu.npy",mmap_mode="r")
    model,_=load_model("CoopER","cuda")
    meta={"checkpoint":model.checkpoint_path,"step":model.checkpoint_step}
    rows=[]
    for center,ctx,z in zip(sample["center_indices"],sample["context_indices"],sample["center_z"]):
        base=r[ctx]
        reference=x[center].astype(np.float64).clip(-1024,3072)
        for i,dose in enumerate(DOSES):
            for v in (1,2):
                dest=DEST/f"z{z:03}"/f"dose{dose}"/f"draw{v}"
                gain_dir=dest/"gains"
                gain_dir.mkdir(parents=True,exist_ok=True)
                inp=torch.from_numpy(normalize_hu(base+delta[i,v-1,ctx]))[None].cuda()
                features,logits,_,_=model.encoder(inp,False)
                for l,maps in enumerate(gains(model,logits)):
                    for b,arr in zip(BANDS,maps[0].cpu().numpy()):
                        save_pair(gain_dir/f"scale{l}_{b}",arr,.8,1.2)
                for key in ("native",*BANDS,"all"):
                    values=logits
                    if key=="all":
                        values=[torch.zeros_like(g) for g in logits]
                    elif key in BANDS:
                        values=[g.clone() for g in logits]
                        for g in values:
                            g[:,BANDS.index(key)]=0
                    feat,_=model.decoder(features,values)
                    image=((model.head(feat)+inp[:,1:2])*2048+1024)[0,0].clamp(-1024,3072).cpu().numpy()
                    name="native" if key=="native" else f"unit_{key}"
                    save_pair(dest/name,image,-160,240)
                    rmse=np.sqrt(np.square(image-reference).mean())
                    if key=="native":
                        original=image
                        original_rmse=rmse
                    rows.append(dict(z=z,dose=dose,draw=v,output=name,
                                     relative_file=str((dest/name).relative_to(DEST)),rmse=rmse,
                                     change_mae=np.abs(image-original).mean(dtype=np.float64),
                                     delta_rmse=rmse-original_rmse))
    df=pd.DataFrame(rows)
    assert len(df)==48*3*2*5
    df.to_csv(DEST/"index.csv",index=False)
    print(df.groupby(["dose","output"])[["change_mae","delta_rmse"]].mean().round(3))
    single=df[df.output.isin(["unit_"+b for b in BANDS])].pivot(index=["z","dose","draw"],columns="output",values="change_mae")
    print("逐输入改变量最大频带",single.idxmax(axis=1).value_counts().to_dict())
    write_json(DEST/"settings.json",dict(patient="L506",center_z=sample["center_z"],doses=DOSES,
        draws=[1,2],checkpoint=meta["checkpoint"],step=meta["step"],inputs=str(DATA/"L506"),
        reference=str(source),bands=BANDS,gain_beta=model.config.gate_beta,
        output_hu=[-1024,3072],display_hu=[-160,240],gain_display=[.8,1.2]))


if __name__=="__main__":
    seed_everything(3407)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    run()
    preview()
