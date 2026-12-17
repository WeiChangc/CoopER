"""一例 LUNA16 结节观察：在单张 Mayo 参考上校准，从原始 MHD 作整卷推理。"""
import argparse
import importlib
from functools import partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.io import normalize_hu, read_json, write_json
from tools.metrics import nps_2d
from tools.runtime import load_model, predict_batch, seed_everything

OUT = Path("outputs/adaptation/CoopER_LUNA16_single_proxy")
RAW = Path("data/raw/LUNA16")
MAYO = Path("data/processed/Mayo2016_fixed_dose_v1/L067")
CHECKPOINT = "outputs/training/CoopER/best.pt"
FIT = list(range(42,53,2))
CHECK = list(range(56,67,2))
MUSCLE = [(380,226),(380,288)]
BINS = np.linspace(.045,.65,9)
FREQ = (BINS[1:]+BINS[:-1])/2


def spectrum(image, spacing, size, rois):
    power, fx, fy = nps_2d(image,rois,patch=size,detrend_deg=1,pixel_mm=(spacing,spacing))
    radial = np.hypot(fy[:,None],fx[None,:])
    return np.array([power[(radial>=lo)&(radial<hi)].mean() for lo,hi in zip(BINS[:-1],BINS[1:])])


def source_and_proxy():
    import SimpleITK as sitk
    from scipy.optimize import least_squares
    uid = "1.3.6.1.4.1.14519.5.2.1.6279.6001.108197895896446896160048741492"
    im = sitk.ReadImage(str(RAW/"subset0"/(uid+".mhd")))
    luna = sitk.GetArrayFromImage(im)
    spacing = im.GetSpacing()[0]
    annotations = pd.read_csv(RAW/"annotations.csv").query("seriesuid==@uid")
    nodules = [dict(xyz=im.TransformPhysicalPointToContinuousIndex((r.coordX,r.coordY,r.coordZ)),
                    diameter_mm=r.diameter_mm) for r in annotations.itertuples()]
    np.save(OUT/"input_hu.npy",luna)
    def luna_curve(zs):
        return np.mean([spectrum(luna[z],spacing,22,MUSCLE) for z in zs],axis=0)
    target = luna_curve(FIT)
    held = luna_curve(CHECK)
    layers = [517,520,523]
    x = np.load(MAYO/"reference_hu.npy",mmap_mode="r")[layers]
    r = np.load("data/processed/Mayo2016_fixed_dose_fbp_reference_v1/L067/fbp_reference_hu.npy",mmap_mode="r")[layers]
    n = np.load(MAYO/"dose_02_hu.npy",mmap_mode="r")[layers]-x
    from tools.io import read_geometry
    pm = read_geometry(MAYO, read_json(MAYO.parent/"meta.json"), "L067")["pixel_spacing_mm"][0]
    mrois = [(378,218),(378,288)]
    # 四个径向控制点按物理频率插值，仅调整已有投影噪声残差的振幅。
    knots = [.08,.25,.44,.63]
    pad = 32
    padded = np.pad(n,((0,0),(pad,pad),(pad,pad)),mode="reflect")
    freq = np.hypot(np.fft.fftfreq(padded.shape[1],pm)[:,None],np.fft.rfftfreq(padded.shape[2],pm))
    fft = np.fft.rfft2(padded,axes=(-2,-1))
    parts = []
    for basis in np.eye(len(knots)):
        filtered = np.fft.irfft2(fft*np.interp(freq,knots,basis),s=padded.shape[-2:],axes=(-2,-1))
        parts.append(filtered[:,pad:-pad,pad:-pad].astype("float32"))
    parts = np.stack(parts)
    # 拟合只读中心层的两个小窗；固定线性去趋势后，各子分量的复谱可相加。
    components = np.concatenate((r[None,1],parts[:,1]))
    size = 24
    yq,xq=np.mgrid[:size,:size]
    design=np.stack((np.ones(size*size),yq.ravel(),xq.ravel()),axis=1)
    win=np.outer(np.hanning(size),np.hanning(size))
    transforms=[]
    for cy,cx in mrois:
        pixels=components[:,cy-12:cy+12,cx-12:cx+12].reshape(len(components),-1).T
        detrended=pixels-design@np.linalg.lstsq(design,pixels,rcond=None)[0]
        transforms.append(np.fft.fft2(detrended.T.reshape(-1,size,size)*win))
    tran=np.stack(transforms,axis=1)
    radial=np.hypot(np.fft.fftfreq(size,pm)[:,None],np.fft.fftfreq(size,pm))
    def curve(weights):
        power=np.abs(np.einsum("i,ijkl->jkl",np.r_[1,weights],tran))**2
        power=power.mean(0)*pm**2/(win**2).sum()
        return np.array([power[(radial>=lo)&(radial<hi)].mean() for lo,hi in zip(BINS[:-1],BINS[1:])])
    def objective(w):
        return np.r_[np.log(curve(w)/target),.10*np.diff(w,2)]
    fit=least_squares(objective,[.4]*4,bounds=(0.,3.))
    proxy = r + np.einsum("i,ijkl->jkl",fit.x,parts).astype("float32")
    curves=dict(luna_fit=target,luna_holdout=held,mayo_raw=spectrum(r[1]+n[1],pm,size,mrois),
                mayo_matched=spectrum(proxy[1],pm,size,mrois),mayo_base=spectrum(r[1],pm,size,mrois))
    np.testing.assert_allclose(curve(fit.x),curves["mayo_matched"],rtol=1e-5)
    pd.DataFrame(dict(frequency=FREQ,**curves)).to_csv(OUT/"spectra.csv",index=False)
    np.savez_compressed(OUT/"support.npz",context_hu=proxy,reference_hu=x[1])
    write_json(OUT/"settings.json",dict(uid=uid,shape=list(luna.shape),spacing_xyz=list(im.GetSpacing()),nodules=nodules,
              fit_slices=FIT,holdout_slices=CHECK,luna_roi_yx=MUSCLE,mayo_roi_yx=mrois,mayo="L067",
              source_layers=layers,mayo_spacing_mm=pm,knots_per_mm=knots,weights=fit.x.tolist(),
              mismatch_db={k:float(np.sqrt(np.mean((10*np.log10(v/held))**2))) for k,v in curves.items()},
              seed=3407,steps=1000,checkpoint=CHECKPOINT))


def run_cooper():
    from calibrate_chest_intra import adapt,setup
    seed_everything(3407)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    support=np.load(OUT/"support.npz")
    luna=np.load(OUT/"input_hu.npy",mmap_mode="r")
    for key in ("frozen","adapted"):
        if key=="frozen":
            model,_=load_model(CHECKPOINT,"cuda")
        else:
            model,groups=setup("dge_beta",CHECKPOINT)
            context=torch.from_numpy(normalize_hu(support["context_hu"])[None]).cuda()
            target=torch.from_numpy(normalize_hu(support["reference_hu"])[None,None]).cuda()
            print(adapt(model,groups,context,target,1000,OUT),flush=True)
        pred=np.lib.format.open_memmap(OUT/f"{key}_hu.npy",mode="w+",dtype="float32",shape=luna.shape)
        for z in range(len(luna)):
            ids=[max(z-1,0),z,min(z+1,len(luna)-1)]
            pred[z]=predict_batch(model,normalize_hu(luna[ids])[None],"cuda")[0]
        del pred,model
        torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","cooper"))
    phase=p.parse_args().phase
    OUT.mkdir(parents=True,exist_ok=True)
    if phase=="prepare":
        source_and_proxy()
    elif phase=="cooper":
        run_cooper()
