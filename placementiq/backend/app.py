from __future__ import annotations
import asyncio, json, logging, queue, threading, time
from functools import lru_cache
from pathlib import Path
from typing import Literal
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from .ml.data import load_frame, split_and_transform, NUMERIC, CATEGORICAL
from .ml.train import TabularMLP, bootstrap

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/"artifacts"
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
log=logging.getLogger("placementiq")
torch.set_num_threads(1)

app=FastAPI(title="PlacementIQ API",version="1.0.0",description="Explainable student placement prediction and regularization lab")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_credentials=False,allow_methods=["*"],allow_headers=["*"])

class Profile(BaseModel):
    cgpa: float=Field(7.2,ge=0,le=10); internships: int=Field(1,ge=0,le=10); projects: int=Field(2,ge=0,le=20)
    backlogs: int=Field(0,ge=0,le=20); coding_score: float=Field(65,ge=0,le=100); communication_score: float=Field(68,ge=0,le=100)
    certifications: int=Field(1,ge=0,le=20); branch: str="CS"; gender: str="Unknown"; workex: str="No"; specialisation: str="Finance"
class WhatIfRequest(BaseModel):
    profile: Profile
    feature: Literal["cgpa","internships","projects","backlogs","coding_score","communication_score","certifications"]
    value: float
class Factor(BaseModel): feature: str; contribution: float; direction: Literal["positive","negative","neutral"]
class Prediction(BaseModel): probability: float; label: Literal["Likely placed","Needs improvement"]; confidence_band: str; top_factors: list[Factor]; model_version: str

_STATE={}
def _load_state():
    if not (ART/"preprocessor.joblib").exists(): bootstrap()
    prep=joblib.load(ART/"preprocessor.joblib")
    model=TabularMLP(len(prep["feature_names"]),.25)
    weights=ART/"final_model.pt"
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)); model.eval()
    _STATE.update(prep=prep,model=model,metrics_path=ART/"metrics.json")

@app.on_event("startup")
def startup(): _load_state()

@app.middleware("http")
async def request_logger(request,call_next):
    started=time.perf_counter()
    try:
        response=await call_next(request)
        return response
    finally: log.info("%s %s %.1fms",request.method,request.url.path,(time.perf_counter()-started)*1000)

def _vector(profile: Profile):
    raw=profile.model_dump(); prep=_STATE["prep"]
    vector={k:float(raw[k]) for k in NUMERIC}
    for c in CATEGORICAL:
        categories=prep["schema"].get(c,[])
        for cat in categories: vector[f"{c}_{cat}"]=float(str(raw[c])==cat)
    arr=pd.DataFrame([[vector.get(f,0.) for f in prep["feature_names"]]],columns=prep["feature_names"],dtype="float32")
    return prep["scaler"].transform(arr).astype("float32"),vector

def _prob(vec):
    with torch.no_grad(): return float(torch.sigmoid(_STATE["model"](torch.from_numpy(vec))).item())

def _explain(profile, baseline_prob):
    # Reference perturbation: one raw feature at a time vs a typical training profile.
    ref=Profile(cgpa=7.0,internships=1,projects=2,backlogs=0,coding_score=65,communication_score=68,certifications=1,branch="CS",gender="Unknown",workex="No",specialisation="Finance")
    ref_vec,_=_vector(ref); ref_logit=float(_STATE["model"](torch.from_numpy(ref_vec)).item())
    base_vec,_=_vector(profile); base_logit=float(_STATE["model"](torch.from_numpy(base_vec)).item())
    deltas=[]
    for feature in NUMERIC+CATEGORICAL:
        raw=profile.model_dump(); raw[feature]=getattr(ref,feature)
        changed=Profile(**raw); v,_=_vector(changed)
        logit=float(_STATE["model"](torch.from_numpy(v)).item())
        deltas.append((feature,base_logit-logit))
    total=sum(d for _,d in deltas)
    # Scale local perturbations to match overall shift from reference while retaining signed ranking.
    scale=(base_logit-ref_logit)/total if abs(total)>1e-7 else 1.0
    contributions=[]
    for feature,d in deltas:
        value=float(np.tanh(d*scale/4)*0.12)
        contributions.append(Factor(feature=feature,contribution=round(value,4),direction="positive" if value>.001 else "negative" if value<-.001 else "neutral"))
    return sorted(contributions,key=lambda x:abs(x.contribution),reverse=True)[:6]

@app.post("/api/v1/predict",response_model=Prediction)
def predict(profile: Profile):
    vec,_=_vector(profile); p=_prob(vec); uncertainty=1.96*np.sqrt(max(p*(1-p),.002)/80)
    return Prediction(probability=round(p,4),label="Likely placed" if p>=.5 else "Needs improvement",confidence_band=f"{max(0,p-uncertainty):.0%}–{min(1,p+uncertainty):.0%}",top_factors=_explain(profile,p),model_version="placementiq-final-v1")

@app.post("/api/v1/whatif")
def whatif(req: WhatIfRequest):
    baseline=_prob(_vector(req.profile)[0]); raw=req.profile.model_dump(); raw[req.feature]=req.value
    updated=Profile(**raw); changed=_prob(_vector(updated)[0])
    return {"baseline_prob":round(baseline,4),"new_prob":round(changed,4),"delta":round(changed-baseline,4)}

@lru_cache(maxsize=1)
def _metrics():
    with open(ART/"metrics.json") as f: return json.load(f)
@app.get("/api/v1/metrics")
def metrics(): return _metrics()

@lru_cache(maxsize=10)
def _curves(model: str):
    return _metrics().get("curves",{}).get(model,[])
@app.get("/api/v1/curves/{model}")
def curves(model: str):
    if model not in ["logistic","plain","l2","dropout","final"]: return {"error":"Unknown model. Choose logistic, plain, l2, dropout, or final."}
    return {"model":model,"epochs":_curves(model)}

@app.get("/api/v1/weights/{model}")
def weights(model: str):
    if model not in ["plain","l2","dropout","final","logistic"]: return {"error":"Unknown model."}
    path=ART/("logistic_model.joblib" if model=="logistic" else f"{model}_model.pt")
    if not path.exists(): path=ART/"final_model.pt"
    if model=="logistic": vals=joblib.load(path).coef_.ravel()
    else:
        state=torch.load(path,map_location="cpu",weights_only=True); vals=np.concatenate([v.detach().numpy().ravel() for k,v in state.items() if "weight" in k])
    counts,edges=np.histogram(vals,bins=24)
    return {"model":model,"bins":[{"from":float(edges[i]),"to":float(edges[i+1]),"count":int(counts[i])} for i in range(len(counts))],"mean_abs":float(np.mean(np.abs(vals))),"weight_norm":float(np.linalg.norm(vals))}

@app.get("/api/v1/health")
def health(): return {"status":"ok","model_loaded":bool(_STATE),"version":"1.0.0"}

@app.get("/api/v1/lab/train")
async def lab_train(dropout: float=Query(.25,ge=0,le=.7),weight_decay: float=Query(.01,ge=0,le=1),hidden_units: int=Query(64,ge=8,le=128),patience: int=Query(10,ge=1,le=20)):
    q=queue.Queue(); stop=threading.Event()
    def worker():
        try:
            df=load_frame(str(ROOT/"data"/"placement.csv")); data=split_and_transform(df)
            X,y,Xv,yv=data[0],data[1],data[2],data[3]
            # Same random seed and same data for both arms; contrast is regularization, not data.
            torch.manual_seed(712); np.random.seed(712)
            plain=TabularMLP(X.shape[1],0.,(hidden_units,max(8,hidden_units//2)))
            reg=TabularMLP(X.shape[1],dropout,(hidden_units,max(8,hidden_units//2)))
            opt1=torch.optim.Adam(plain.parameters(),lr=.009); opt2=torch.optim.Adam(reg.parameters(),lr=.009,weight_decay=weight_decay)
            lossfn=nn.BCEWithLogitsLoss(); tx=torch.from_numpy(X); ty=torch.from_numpy(y.astype("float32")); vx=torch.from_numpy(Xv); vy=torch.from_numpy(yv.astype("float32"))
            start=time.perf_counter(); best=1e9; wait=0
            for epoch in range(1,61):
                if time.perf_counter()-start>2.8: break
                plain.train(); reg.train()
                for model,opt in [(plain,opt1),(reg,opt2)]:
                    opt.zero_grad(); lossfn(model(tx),ty).backward(); opt.step()
                plain.eval(); reg.eval()
                with torch.no_grad():
                    ptl=float(lossfn(plain(tx),ty)); pvl=float(lossfn(plain(vx),vy)); rtl=float(lossfn(reg(tx),ty)); rvl=float(lossfn(reg(vx),vy))
                q.put({"epoch":epoch,"plain":{"train_loss":ptl,"val_loss":pvl},"regularized":{"train_loss":rtl,"val_loss":rvl},"elapsed":round(time.perf_counter()-start,2)})
                if rvl<best-1e-4: best=rvl; wait=0
                else: wait+=1
                if wait>=patience: break
        except Exception as e: q.put({"error":str(e)})
        finally: q.put(None)
    threading.Thread(target=worker,daemon=True).start()
    async def events():
        while True:
            try: item=await asyncio.to_thread(q.get,True,3.2)
            except queue.Empty:
                yield "event: done\ndata: {}\n\n"; break
            if item is None: yield "event: done\ndata: {}\n\n"; break
            yield f"event: epoch\ndata: {json.dumps(item)}\n\n"
    return StreamingResponse(events(),media_type="text/event-stream",headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})
