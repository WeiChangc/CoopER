"""仅校准一次，将同一个参数补丁应用于 CQ500 十例的 10% 剂量双实现。"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch

from calibrate_chest_intra import adapt, setup
from predict_brain import groups
from tools.io import normalize_hu, read_json, write_json
from tools.runtime import seed_everything, predict_batch


DEST = Path("outputs/adaptation/CoopER_CQ500_single_slice_10pct")
SUPPORT = "2"
STATE = 2


def cases():
    for p, draw, state, src, base in groups():
        if state == STATE:
            yield p, draw, src, base


def context(low, z):
    return normalize_hu(low[[max(0,z-1), z, min(len(low)-1,z+1)]])[None]


def infer():
    seed_everything(3407)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    p, draw, src, archive = next(cases())
    assert (p, draw) == (SUPPORT, 1)
    cond = read_json(src.parent/"meta.json")["conditions"]
    assert next(c for c in cond if c["id"] == STATE)["dose_fraction"] == .1
    low = np.load(src/"dose_02_hu.npy",mmap_mode="r")
    reference = np.load(src/"reference_hu.npy",mmap_mode="r")
    center = len(low)//2
    checkpoint = read_json(archive/"cooper/complete.json")["weights"]["checkpoint"]
    model, params = setup("dge_beta", checkpoint)
    inputs = context(low, center)
    original = np.load(archive/"cooper/prediction_hu.npy",mmap_mode="r")
    np.testing.assert_allclose(predict_batch(model,inputs,"cuda")[0], original[center], atol=.02, rtol=0)
    write_json(DEST/"settings.json", dict(patient=SUPPORT,center=center,draw=1,state=STATE,
               checkpoint=checkpoint,steps=1000,dose_fraction=.1,lr_dge=.0001,lr_beta=.02,seed=3407))
    if (DEST/"adapter.pt").exists():
        model.load_state_dict(torch.load(DEST/"adapter.pt",weights_only=True),strict=False)
    else:
        target = torch.from_numpy(normalize_hu(reference[center])[None,None]).cuda()
        print(adapt(model,params,torch.from_numpy(inputs).cuda(),target,1000,DEST),flush=True)
    model.requires_grad_(False)
    for p, draw, src, _ in cases():
        folder = DEST/p/f"draw{draw}"
        path = folder/"prediction_hu.npy"
        if path.exists():
            continue
        folder.mkdir(parents=True,exist_ok=True)
        low = np.load(src/"dose_02_hu.npy",mmap_mode="r")
        tmp = path.with_suffix(".tmp")
        out = np.lib.format.open_memmap(tmp,mode="w+",dtype="float32",shape=low.shape)
        for z in range(len(low)):
            out[z] = predict_batch(model,context(low,z),"cuda")[0]
        del out
        tmp.replace(path)
        print(p,draw,len(low),flush=True)


@torch.inference_mode()
def score_results():
    from tools.metrics import calibration_metrics
    center = read_json(DEST/"settings.json")["center"]
    rows = []
    for p, draw, src, base in cases():
        ref = np.load(src/"reference_hu.npy",mmap_mode="r")
        vol = np.load(DEST/p/f"draw{draw}/prediction_hu.npy",mmap_mode="r")
        images = {k:np.load(base/k/"prediction_hu.npy",mmap_mode="r") for k in ("cooper",)}
        images.update(input=np.load(src/"dose_02_hu.npy",mmap_mode="r"),adapted=vol)
        for z in range(len(ref)):
            if p == SUPPORT and abs(z-center)<=2:
                continue
            mask = (ref[z]>=0) & (ref[z]<=80)
            for name, array in images.items():
                psnr, ssim, rmse = calibration_metrics(array[z],ref[z])
                metrics = dict(psnr_db=psnr,ssim=ssim,rmse_01=rmse)
                # 参考软组织强度范围的误差在 HU 原尺度计算，与作者的全图指标分开。
                delta = array[z][mask].astype(np.float64)-ref[z][mask]
                rows.append(dict(patient=p,draw=draw,z=z,model=name,**metrics,
                                 soft_sse=delta@delta,soft_pixels=len(delta)))
    frame = pd.DataFrame(rows)
    frame.to_csv(DEST/"per_slice.csv",index=False)
    grouped = frame.groupby(["patient","model"])
    metrics = ["psnr_db","ssim","rmse_01"]
    patients = grouped[metrics].mean()
    patients["soft_rmse_hu"] = (grouped.soft_sse.sum()/grouped.soft_pixels.sum())**.5
    patients["centers"] = grouped.z.nunique()
    patients = patients.reset_index()
    patients.to_csv(DEST/"per_patient.csv",index=False)
    external = patients[patients.patient!=SUPPORT]
    summary = external.groupby("model")[metrics+["soft_rmse_hu"]].agg(["mean","std"])
    summary.to_csv(DEST/"external9.csv")
    print(summary.to_string(), flush=True)


def plot_examples():
    """按病例清单固定取支持例和首个外部例，用同一个脑窗显示第二次采样。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    patients = [p for p,draw,_,_ in cases() if draw==1][:2]
    fig, axes = plt.subplots(2,4,figsize=(12,5),layout="constrained")
    for p, draw, src, base in cases():
        if draw!=2 or p not in patients:
            continue
        files = (src/"dose_02_hu.npy",base/"cooper/prediction_hu.npy",
                 DEST/p/"draw2/prediction_hu.npy",src/"reference_hu.npy")
        for ax,path,title in zip(axes[patients.index(p)],files,
                                 ("Simulated input","Frozen CoopER","Adapted CoopER","Reference")):
            vol = np.load(path,mmap_mode="r")
            z = len(vol)//4 if p==SUPPORT else len(vol)//2
            ax.imshow(vol[z],cmap="gray",vmin=0,vmax=80,interpolation="nearest")
            ax.set(xticks=[],yticks=[])
            if p==SUPPORT:
                ax.set_title(title)
            if path==files[0]:
                ax.set_ylabel(f"CQ500-{p} | z={z}")
    fig.supxlabel("Display window [0, 80] HU")
    fig.savefig(DEST/"brain_window.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["infer","score","plot"])
    phase = parser.parse_args().phase
    if phase=="infer":
        infer()
    elif phase=="score":
        score_results()
    else:
        plot_examples()