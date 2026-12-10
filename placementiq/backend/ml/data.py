"""Defensive placement data ingestion, synthetic fallback, and leakage-safe prep."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
NUMERIC = ["cgpa", "internships", "projects", "backlogs", "coding_score", "communication_score", "certifications"]
CATEGORICAL = ["branch", "gender", "workex", "specialisation"]
TARGET = "placed"

ALIASES = {
    "gender": ["gender"], "ssc_p": ["ssc_p", "ssc", "secondary", "ssc percentage"],
    "hsc_p": ["hsc_p", "hsc", "higher_secondary"], "degree_p": ["degree_p", "degree", "degree_percentage"],
    "etest_p": ["etest_p", "etest", "entrance_test"], "mba_p": ["mba_p", "mba", "mba_percentage"],
    "workex": ["workex", "work_experience", "work experience"], "specialisation": ["specialisation", "specialization"],
    "status": ["status", "placed", "placement", "target"]
}

def synthetic_data(n: int = 600, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cgpa = np.clip(rng.normal(7.15, 1.05, n), 4.2, 10)
    internships = np.clip(rng.poisson(1.15, n), 0, 5)
    projects = np.clip(rng.poisson(2.1, n), 0, 8)
    backlogs = np.clip(rng.poisson(.35, n), 0, 4)
    coding = np.clip(28 + 6.4 * (cgpa - 5) + 5.0 * internships + rng.normal(0, 13, n), 15, 100)
    communication = np.clip(rng.normal(66 + 2.6 * (cgpa - 7) + 3.2 * projects, 11, n), 20, 100)
    certs = np.clip(rng.poisson(1.25, n), 0, 7)
    branch = rng.choice(["CS", "IT", "ECE", "Mechanical", "Civil", "Commerce"], n, p=[.28,.2,.2,.13,.1,.09])
    gender = rng.choice(["Female", "Male"], n)
    workex = rng.choice(["Yes", "No"], n, p=[.31,.69])
    specialisation = rng.choice(["Marketing", "Finance"], n)
    score = (1.05*(cgpa-6.5) + .44*internships + .12*projects - .62*backlogs + .022*(coding-60) + .012*(communication-60) + .16*certs + .35*(branch=="CS") + .22*(branch=="IT") + .45*(workex=="Yes") + rng.normal(0, .95, n))
    probability = 1/(1+np.exp(-score))
    placed = rng.binomial(1, probability)
    return pd.DataFrame({"cgpa":cgpa,"internships":internships,"projects":projects,"backlogs":backlogs,"coding_score":coding,"communication_score":communication,"certifications":certs,"branch":branch,"gender":gender,"workex":workex,"specialisation":specialisation,"placed":placed})

def load_frame(path: str) -> pd.DataFrame:
    try:
        raw = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return synthetic_data()
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    cols = {}
    for canonical, aliases in ALIASES.items():
        for alias in aliases:
            if alias in raw.columns:
                cols[canonical] = raw[alias]
                break
    n = len(raw)
    def first(*names, default=None):
        for name in names:
            if name in raw.columns: return raw[name]
        return default
    # Map both the common Kaggle fields and the richer synthetic profile into one stable schema.
    out = pd.DataFrame(index=raw.index)
    def numeric(name, aliases, default):
        s = first(*aliases)
        return pd.to_numeric(s, errors="coerce") if s is not None else pd.Series(default, index=raw.index)
    ssc = numeric("ssc", ["ssc_p","ssc","secondary"], 65)
    hsc = numeric("hsc", ["hsc_p","hsc","higher_secondary"], 65)
    deg = numeric("degree", ["degree_p","degree","degree_percentage"], 65)
    mba = numeric("mba", ["mba_p","mba","mba_percentage"], 65)
    etest = numeric("etest", ["etest_p","etest","entrance_test"], 65)
    out["cgpa"] = numeric("cgpa", ["cgpa"], np.nan).fillna((ssc+hsc+deg)/30)
    out["internships"] = numeric("internships", ["internships","internship_count"], 1).fillna(1)
    out["projects"] = numeric("projects", ["projects","project_count"], 2).fillna(2)
    out["backlogs"] = numeric("backlogs", ["backlogs","backlog_count"], 0).fillna(0)
    out["coding_score"] = numeric("coding", ["coding_score","coding","etest_p"], np.nan).fillna(etest)
    out["communication_score"] = numeric("communication", ["communication_score","communication"], np.nan).fillna((hsc+mba)/2)
    out["certifications"] = numeric("certs", ["certifications","certificates"], 1).fillna(1)
    for c, aliases, default in [("branch",["branch","degree_t","degree_type"],"Other"),("gender",["gender"],"Unknown"),("workex",["workex","work_experience"],"No"),("specialisation",["specialisation","specialization","specialisation"],"Other")]:
        s = first(*aliases)
        out[c] = s.fillna(default).astype(str) if s is not None else default
    target = first("placed","status","placement","target")
    if target is None: return synthetic_data()
    out[TARGET] = target.astype(str).str.lower().map({"placed":1,"yes":1,"1":1,"true":1,"not placed":0,"no":0,"0":0,"false":0,"not_placed":0})
    if out[TARGET].isna().any():
        out[TARGET] = pd.to_numeric(target, errors="coerce").fillna(0).astype(int).clip(0,1)
    out = out.replace([np.inf,-np.inf], np.nan)
    for c in NUMERIC: out[c] = pd.to_numeric(out[c], errors="coerce").fillna(out[c].median())
    for c in CATEGORICAL: out[c] = out[c].fillna("Unknown").astype(str)
    return out.reset_index(drop=True)

def split_and_transform(df: pd.DataFrame):
    X = df[NUMERIC + CATEGORICAL].copy()
    y = df[TARGET].astype(int).to_numpy()
    idx = np.arange(len(y))
    train_idx, rest_idx = train_test_split(idx, test_size=.30, random_state=SEED, stratify=y)
    val_idx, test_idx = train_test_split(rest_idx, test_size=.50, random_state=SEED, stratify=y[rest_idx])
    # Fit encoders/scaler on training rows only; align held-out columns to train schema.
    train_cat = pd.get_dummies(X.iloc[train_idx][CATEGORICAL], dtype=float)
    categories = list(train_cat.columns)
    def encode(rows):
        cats = pd.get_dummies(rows[CATEGORICAL], dtype=float).reindex(columns=categories, fill_value=0)
        return pd.concat([rows[NUMERIC].reset_index(drop=True), cats.reset_index(drop=True)], axis=1)
    raw_train = encode(X.iloc[train_idx]); raw_val = encode(X.iloc[val_idx]); raw_test = encode(X.iloc[test_idx])
    scaler = StandardScaler().fit(raw_train)
    feature_names = list(raw_train.columns)
    return (scaler.transform(raw_train).astype("float32"), y[train_idx], scaler.transform(raw_val).astype("float32"), y[val_idx], scaler.transform(raw_test).astype("float32"), y[test_idx], scaler, feature_names, (train_idx,val_idx,test_idx), X)
