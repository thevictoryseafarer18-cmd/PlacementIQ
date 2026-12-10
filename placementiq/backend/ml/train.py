from __future__ import annotations
import argparse, json, os, random
from pathlib import Path
import joblib
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from .data import load_frame, split_and_transform, NUMERIC, CATEGORICAL

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
DATA = ROOT / "data" / "placement.csv"

class TabularMLP(nn.Module):
    def __init__(self, input_dim, dropout=0.0, hidden=(64,32)):
        super().__init__()
        # Deliberately omit BatchNorm: small tabular batches produce noisy batch statistics and train/inference mismatch.
        self.layers = nn.Sequential(nn.Linear(input_dim,hidden[0]),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden[0],hidden[1]),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden[1],1))
    def forward(self,x): return self.layers(x).squeeze(-1)

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)

def scores(y, p):
    pred = (np.asarray(p)>=.5).astype(int)
    return {"accuracy":float(accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),"roc_auc":float(roc_auc_score(y,p)) if len(np.unique(y))>1 else .5}

def fit_one(kind, data, seed, epochs=35, dropout=.25, weight_decay=.01, patience=10, hidden=(64,32), save_path=None):
    Xtr,ytr,Xv,yv,Xte,yte,*_=data
    seed_everything(seed)
    if kind=="logistic":
        model=LogisticRegression(max_iter=500,random_state=seed,class_weight="balanced").fit(Xtr,ytr)
        p=model.predict_proba(Xte)[:,1]
        ptr=model.predict_proba(Xtr)[:,1]; pv=model.predict_proba(Xv)[:,1]
        curve=[{"epoch":1,"train_loss":float(log_loss(ytr,ptr)),"val_loss":float(log_loss(yv,pv)),"train_acc":float(((ptr>=.5)==ytr).mean()),"val_acc":float(((pv>=.5)==yv).mean()),"weight_norm":float(np.linalg.norm(model.coef_))}]
        return model,scores(yte,p),curve
    reg = kind in ("l2","final"); drop = dropout if kind in ("dropout","final") else 0.
    model=TabularMLP(Xtr.shape[1],drop,hidden)
    opt=torch.optim.Adam(model.parameters(),lr=.008,weight_decay=weight_decay if reg else 0.)
    loss_fn=nn.BCEWithLogitsLoss()
    tx=torch.from_numpy(Xtr); ty=torch.from_numpy(ytr.astype("float32")); vx=torch.from_numpy(Xv); vy=torch.from_numpy(yv.astype("float32"))
    best=float("inf"); best_state=None; patience_count=0; curves=[]
    for epoch in range(1, epochs+1):
        model.train(); opt.zero_grad(); logits=model(tx); loss=loss_fn(logits,ty); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            tl=float(loss_fn(model(tx),ty)); vl=float(loss_fn(model(vx),vy)); trp=torch.sigmoid(model(tx)).numpy(); vp=torch.sigmoid(model(vx)).numpy()
            tracc=float(((trp>=.5)==ytr).mean()); vacc=float(((vp>=.5)==yv).mean())
            norm=float(torch.sqrt(sum((p.detach()**2).sum() for p in model.parameters())).item())
        curves.append({"epoch":epoch,"train_loss":tl,"val_loss":vl,"train_acc":tracc,"val_acc":vacc,"weight_norm":norm})
        if kind=="final":
            if vl < best-1e-5:
                best=vl; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}; patience_count=0
            else:
                patience_count+=1
                if patience_count>=patience: break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(): p=torch.sigmoid(model(torch.from_numpy(Xte))).numpy()
    if save_path: torch.save(model.state_dict(),save_path)
    return model,scores(yte,p),curves

def run_benchmark(epochs=35, dropout=.25, weight_decay=.01, seeds=5):
    ART.mkdir(parents=True,exist_ok=True)
    df=load_frame(str(DATA)); data=split_and_transform(df)
    Xtr,ytr,Xv,yv,Xte,yte,scaler,features,idx,rawX=data
    kinds=["logistic","plain","l2","dropout","final"]
    report={}; all_curves={}; trained={}
    seedlist=list(range(100,100+seeds))
    for kind in kinds:
        entries=[]; run_curves=[]
        for i,seed in enumerate(seedlist):
            path=(ART/f"{kind}_model.pt") if i==seeds-1 and kind!="logistic" else None
            model,metric,curve=fit_one(kind,data,seed,epochs,dropout,weight_decay,10,save_path=path)
            entries.append(metric); run_curves.append(curve)
            if i==seeds-1:
                trained[kind]=model
                if kind=="logistic": joblib.dump(model,ART/"logistic_model.joblib")
        all_curves[kind]=run_curves[-1]
        keys=entries[0].keys()
        report[kind]={k:{"mean":float(np.mean([x[k] for x in entries])),"std":float(np.std([x[k] for x in entries]))} for k in keys}
    # Global permutation importance on validation for the selected model.
    model=trained["final"]
    rng=np.random.default_rng(42)
    with torch.no_grad(): base_prob=torch.sigmoid(model(torch.from_numpy(Xv))).numpy()
    base=(base_prob>=.5).astype(int); base_acc=float((base==yv).mean()); importance=[]
    for j,name in enumerate(features):
        vals=[]
        for _ in range(4):
            perm=Xv.copy(); perm[:,j]=perm[rng.permutation(len(perm)),j]
            with torch.no_grad(): pp=torch.sigmoid(model(torch.from_numpy(perm))).numpy()
            vals.append(base_acc-float(((pp>=.5).astype(int)==yv).mean()))
        importance.append({"feature":name,"importance":float(np.mean(vals))})
    importance.sort(key=lambda z:z["importance"],reverse=True)
    frac_pos,mean_pred=calibration_curve(yv,base_prob,n_bins=10,strategy="uniform")
    metrics={"version":"1.0.0","seed":42,"split_sizes":{"train":len(Xtr),"validation":len(Xv),"test":len(Xte)},"models":report,"curves":all_curves,"global_importance":importance[:15],"calibration":{"brier":float(brier_score_loss(yv,base_prob)),"observed":frac_pos.tolist(),"predicted":mean_pred.tolist()},"config":{"epochs":epochs,"seeds":seedlist,"dropout":dropout,"weight_decay":weight_decay}}
    joblib.dump({"scaler":scaler,"feature_names":features,"numeric":NUMERIC,"categorical":CATEGORICAL,"schema":{c:sorted(rawX[c].astype(str).unique().tolist()) for c in CATEGORICAL},"reference":_reference(rawX.iloc[idx[0]],features,scaler),"model_kind":"final"},ART/"preprocessor.joblib")
    # Save validation model weights histogram and reference data for API.
    torch.save(model.state_dict(),ART/"final_model.pt")
    with open(ART/"metrics.json","w") as f: json.dump(metrics,f,indent=2)
    return metrics

def _reference(row, features, scaler):
    # API uses raw-profile defaults and transforms through preprocessor; this is a schema marker.
    return {k:(float(row[k]) if k in row and isinstance(row[k],(int,float,np.number)) else str(row[k]) if k in row else 0) for k in row.index}

def bootstrap():
    """Cheap artifact setup for first launch; full benchmark is opt-in via CLI."""
    if (ART/"final_model.pt").exists() and (ART/"preprocessor.joblib").exists() and (ART/"metrics.json").exists(): return
    run_benchmark(epochs=18,seeds=1)

if __name__=="__main__":
    p=argparse.ArgumentParser(description="Train PlacementIQ models on a shared split")
    p.add_argument("--epochs",type=int,default=35); p.add_argument("--dropout",type=float,default=.25); p.add_argument("--weight-decay",type=float,default=.01); p.add_argument("--seeds",type=int,default=5)
    a=p.parse_args(); print(json.dumps(run_benchmark(a.epochs,a.dropout,a.weight_decay,a.seeds),indent=2))
