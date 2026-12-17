"""回读十例脑部预测，按项目及作者的窗口分别评分，并做患者等权汇总。"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from predict_brain import OUT, MODELS, groups, read_json, write_json
from tools.metrics import paired_metrics, calibration_metrics


def verify_gains(base, length):
    for l in range(3):
        v = np.load(base/"cooper"/f"gain_s{l}.npy",mmap_mode="r")
        assert v.shape==(length,3,256>>l,256>>l) and v.dtype==np.float32
        assert v.min()>=.799999 and v.max()<=1.200001


def process(p,draw,state,src,base,key,protocol,pool):
    dest=base/key
    metric_file=dest/f"{protocol}.csv"
    if metric_file.is_file():
        return
    low=np.load(src/f"dose_{state:02d}_hu.npy",mmap_mode="r")
    x=np.load(src/"reference_hu.npy",mmap_mode="r")
    a=low if key=="input" else np.load(dest/"prediction_hu.npy",mmap_mode="r")
    assert a.shape==x.shape
    if key!="input":
        assert a.dtype==np.float32 and np.isfinite(a).all()
    dest.mkdir(parents=True,exist_ok=True)
    if protocol=="project":
        def score_z(z):
            return dict(z=z,**paired_metrics(a[z],x[z]))
        rows=list(pool.map(score_z,range(len(x))))
        if key=="cooper":
            verify_gains(base,len(x))
            noise=np.load(base/"input_minus_reference_hu.npy",mmap_mode="r")
            for z in (0,len(x)//2,len(x)-1):
                np.testing.assert_array_equal(noise[z],low[z].astype(np.float32)-x[z])
    else:
        rows=[]
        for z in range(len(x)):
            psnr, ssim, rmse = calibration_metrics(a[z], x[z])
            rows.append(dict(z=z, psnr_db=psnr, ssim=ssim, rmse_01=rmse))
    df=pd.DataFrame(rows)
    assert np.isfinite(df.to_numpy()).all()
    df.to_csv(metric_file.with_suffix(".tmp"),index=False)
    metric_file.with_suffix(".tmp").replace(metric_file)


def summarize(protocol):
    frames=[]
    for p,draw,state,src,base in groups():
        for model in ("input",*MODELS):
            df=pd.read_csv(base/model/f"{protocol}.csv")
            frames.append(df.assign(patient=p,draw=draw,state=state,model=model))
    all_rows=pd.concat(frames,ignore_index=True)
    all_rows.to_csv(OUT/f"{protocol}_per_slice.csv",index=False)
    cols=[c for c in df.columns if c!="z"]
    by_dose=all_rows.groupby(["patient","state","model"])[cols].mean()
    by_dose.to_csv(OUT/f"{protocol}_patient_dose.csv")
    by_dose.groupby(["state","model"]).agg(["mean","std"]).to_csv(OUT/f"{protocol}_by_dose.csv")
    by_patient=by_dose.groupby(["patient","model"]).mean()
    by_patient.to_csv(OUT/f"{protocol}_by_patient.csv")
    by_patient.groupby("model").agg(["mean","std"]).to_csv(OUT/f"{protocol}_overall.csv")
    print(protocol,by_patient.groupby("model").mean().to_string(),flush=True)


def run(protocol,workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group in groups():
            base = group[-1]
            for key in ("input", *MODELS):
                if key != "input" and not (base / key / "complete.json").is_file():
                    raise FileNotFoundError(f"请先完成 CQ500 预测导出：{base / key}")
                process(*group, key, protocol, pool)
    summarize(protocol)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",choices=("project","calibration"),required=True)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    run(args.protocol,args.workers)