import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.ml.data import synthetic_data,split_and_transform,load_frame
from backend.ml.train import TabularMLP
import torch

def test_synthetic_data_and_stratified_splits():
    df=synthetic_data(600,42); assert len(df)==600 and df.placed.nunique()==2
    tr,yt,va,yv,te,yte,scaler,names,idx,raw=split_and_transform(df)
    assert tr.shape[0]==420 and va.shape[0]==90 and te.shape[0]==90
    assert tr.shape[1]==len(names) and all(x.dtype.name=='float32' for x in (tr,va,te))

def test_network_returns_logits():
    model=TabularMLP(12,.25)
    out=model(torch.zeros(4,12)); assert out.shape==(4,) and torch.isfinite(out).all()
