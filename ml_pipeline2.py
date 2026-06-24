#!/usr/bin/env python3
"""
ml_pipeline.py — Bladder cancer prediction, ML + SHAP pipeline.
S. el Bouhaddani, 2025.

Called from R via system(). Reads imp_data/, writes py_results/.
Models: GLM, elastic-net, XGBoost, GAM (spline + enet), GBM, SVM-RBF.
All evaluation metrics from held-out CV folds.
"""

import os, sys, time, json, warnings

# ── Limit BLAS/OpenMP threads per worker (must be set BEFORE numpy import) ──
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["OPENBLAS_NUM_THREADS"]   = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"   # macOS Accelerate

import numpy as np
import pandas as pd
from pathlib import Path
from itertools import product as grid_product
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler, OneHotEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (roc_auc_score, f1_score, confusion_matrix,
                              roc_curve)
import xgboost as xgb
import shap
from joblib import Parallel, delayed

# ── Fix shap/xgboost compat ─────────────────────────────────────────────
# Newer XGBoost stores base_score as '[0.5]' (with brackets).
# shap does float(base_score) which raises ValueError.
import shap.explainers._tree as _shap_tree
_orig_XGBLoader_init = _shap_tree.XGBTreeModelLoader.__init__

def _fixed_XGBLoader_init(self, xgb_model):
    try:
        _orig_XGBLoader_init(self, xgb_model)
    except ValueError as e:
        if "could not convert string to float" not in str(e):
            raise
        cfg = json.loads(xgb_model.save_config())
        bs = cfg["learner"]["learner_model_param"]["base_score"]
        self.base_score = float(bs.strip("[]"))

_shap_tree.XGBTreeModelLoader.__init__ = _fixed_XGBLoader_init

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── Config ──────────────────────────────────────────────────────────────────
INPUT_DIR  = Path("imp_data")
OUTPUT_DIR = Path("py_results")
OUTPUT_DIR.mkdir(exist_ok=True)
K       = 10
SEED    = 42
N_JOBS  = 4   # parallel workers (= M4 Air performance cores)
METHODS = ["glm", "glmnet", "xgboost", "gam", "gbm", "svm"]

# ── Focused grids (based on R tuning across 20 imputations) ─────────────────
# XGBoost: depth 2-5, eta 0.10-0.20, gamma 0-0.1, best_iter mostly < 70
XGB_GRID = list(grid_product(
    [2, 3, 4, 5],                                    # max_depth
    np.round(np.arange(0.10, 0.22, 0.02), 2),        # eta
    [0, 0.001, 0.01, 0.1]))                           # gamma
XGB_NROUNDS = 300  # early stopping

# Elastic-net: alpha 0-1, lambda ~0.0001-0.5 → C ~2-10000
ENET_L1 = np.round(np.linspace(0, 1, 11), 1)
ENET_CS = np.logspace(-0.3, 4, 25)

# GBM: n_trees 100-1700, shrinkage 0.0005-0.05, depth=2, minobs=10
GBM_NTREES = np.linspace(100, 1700, 10, dtype=int)
GBM_LR     = np.concatenate([[0.0005], np.round(np.linspace(0.003, 0.05, 10), 4)])

# SVM-RBF: gamma ~0.001-0.0625, C 0.5-128
SVM_C     = 2.0 ** np.arange(-1, 8, 1)
SVM_GAMMA = 2.0 ** np.arange(-10, -3, 2)


# ── Timer ───────────────────────────────────────────────────────────────────
class Timer:
    def __init__(self, total):
        self.total, self.done, self.t0 = total, 0, time.time()

    def tick(self, label=""):
        self.done += 1
        el  = time.time() - self.t0
        eta = el / self.done * (self.total - self.done) if self.done else 0
        m_el,  s_el  = divmod(int(el), 60)
        m_eta, s_eta = divmod(int(eta), 60)
        print(f"  [{self.done}/{self.total}] {label:<28s} "
              f"| elapsed {m_el:02d}:{s_el:02d} "
              f"| ETA {m_eta:02d}:{s_eta:02d}", flush=True)


# ── Metrics ─────────────────────────────────────────────────────────────────
def calc_metrics(y, prob, thr=0.5):
    """AUC, sens, spec, PPV, NPV, F1 on a single fold."""
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y, prob) if len(np.unique(y)) > 1 else np.nan
    return dict(auc=auc,
                sens=tp / (tp + fn) if (tp + fn) else 0.0,
                spec=tn / (tn + fp) if (tn + fp) else 0.0,
                ppv =tp / (tp + fp) if (tp + fp) else 0.0,
                npv =tn / (tn + fn) if (tn + fn) else 0.0,
                f1  =f1_score(y, pred, zero_division=0))


# ── Load metadata ───────────────────────────────────────────────────────────
with open(INPUT_DIR / "metadata.json") as f:
    meta = json.load(f)

cont_cols   = meta["cont_cols"]
cat_cols    = meta["cat_cols"]
n_imp       = meta["n_imp"]
outcome     = meta["outcome"]
event_level = meta["event_level"]

print(f"\n{'='*70}")
print(f"ML pipeline | {n_imp} imputations x {len(METHODS)} methods x {K}-fold CV")
print(f"Continuous : {cont_cols}")
print(f"Categorical: {cat_cols}")
print(f"Outcome    : {outcome} (event = '{event_level}')")
print(f"Grid sizes : XGB={len(XGB_GRID)}, enet={len(ENET_L1)*len(ENET_CS)}, "
      f"GBM={len(GBM_NTREES)*len(GBM_LR)}, SVM={len(SVM_C)*len(SVM_GAMMA)}")
print(f"{'='*70}\n")

# ── Encoder ─────────────────────────────────────────────────────────────────
df0   = pd.read_csv(INPUT_DIR / "imp_1.csv")
X0_df = df0.drop(columns=[outcome])
ohe   = OneHotEncoder(drop="first", sparse_output=False,
                      handle_unknown="infrequent_if_exist")
ohe.fit(X0_df[cat_cols])
ohe_names      = list(ohe.get_feature_names_out(cat_cols))
feat_names_enc = cont_cols + ohe_names
n_cont         = len(cont_cols)

assert "OverallSurvival" not in df0.columns, \
    "OverallSurvival found — must be excluded before ML!"


def encode_Xy(df):
    """Encoded X, binary y (1=event), raw X_df."""
    X_df  = df.drop(columns=[outcome])
    y     = (df[outcome] == event_level).astype(int).values
    X_num = X_df[cont_cols].values.astype(float)
    X_cat = ohe.transform(X_df[cat_cols])
    return np.hstack([X_num, X_cat]), y, X_df


# ── GAM spline ─────────────────────────────────────────────────────────────
def gam_transform(X_tr, X_te=None, n_knots=5):
    """Cubic B-spline on continuous cols only."""
    sp = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
    Xsp = sp.fit_transform(X_tr[:, :n_cont])
    Xg  = np.hstack([Xsp, X_tr[:, n_cont:]])
    if X_te is not None:
        Xg_te = np.hstack([sp.transform(X_te[:, :n_cont]), X_te[:, n_cont:]])
        return Xg, Xg_te, sp
    return Xg, sp


# ── Penalty helper ──────────────────────────────────────────────────────────
def _make_lr(C, l1_ratio):
    """LogisticRegression using sklearn >=1.8 API (no penalty param)."""
    return LogisticRegression(
        C=C, l1_ratio=l1_ratio,
        solver="saga", max_iter=10000, random_state=SEED)


# ── Tuning ──────────────────────────────────────────────────────────────────
def tune_enet(X, y):
    sc  = StandardScaler().fit(X)
    Xs  = sc.transform(X)
    skf = StratifiedKFold(K, shuffle=True, random_state=SEED)
    best = dict(auc=-1.0)
    for l1 in ENET_L1:
        for C in ENET_CS:
            aucs = []
            for tr, te in skf.split(Xs, y):
                mdl = _make_lr(float(C), float(l1))
                mdl.fit(Xs[tr], y[tr])
                aucs.append(roc_auc_score(y[te], mdl.predict_proba(Xs[te])[:, 1]))
            m = np.mean(aucs)
            if m > best["auc"]:
                best = dict(auc=m, C=float(C), l1_ratio=float(l1))
    return best


def tune_xgb(X, y):
    dtrain = xgb.DMatrix(X, label=y)
    best   = dict(auc=-1.0)
    for md, eta, gam in XGB_GRID:
        params = dict(booster="gbtree", objective="binary:logistic",
                      eval_metric="auc", max_depth=int(md),
                      eta=float(eta), gamma=float(gam),
                      colsample_bytree=1, min_child_weight=1, subsample=1,
                      seed=SEED, nthread=1)
        cv = xgb.cv(params, dtrain, num_boost_round=XGB_NROUNDS,
                     nfold=K, early_stopping_rounds=50,
                     stratified=True, verbose_eval=False, seed=SEED)
        auc_col = [c for c in cv.columns if "test" in c and "mean" in c][0]
        auc = cv[auc_col].max()
        if auc > best["auc"]:
            best = dict(auc=auc, params=params,
                        nrounds=int(cv[auc_col].idxmax() + 1))
    return best


def tune_gbm(X, y):
    skf  = StratifiedKFold(K, shuffle=True, random_state=SEED)
    best = dict(auc=-1.0)
    for nt in GBM_NTREES:
        for lr in GBM_LR:
            aucs = []
            for tr, te in skf.split(X, y):
                mdl = GradientBoostingClassifier(
                    n_estimators=int(nt), learning_rate=float(lr),
                    max_depth=2, min_samples_leaf=10,
                    loss="exponential", random_state=SEED)
                mdl.fit(X[tr], y[tr])
                aucs.append(roc_auc_score(y[te], mdl.predict_proba(X[te])[:, 1]))
            m = np.mean(aucs)
            if m > best["auc"]:
                best = dict(auc=m, n_estimators=int(nt), learning_rate=float(lr))
    return best


def tune_svm(X, y):
    sc  = StandardScaler().fit(X)
    skf = StratifiedKFold(K, shuffle=True, random_state=SEED)
    best = dict(auc=-1.0)
    for C in SVM_C:
        for gam in SVM_GAMMA:
            aucs = []
            for tr, te in skf.split(X, y):
                mdl = SVC(C=float(C), gamma=float(gam), kernel="rbf",
                          probability=True, random_state=SEED)
                mdl.fit(sc.transform(X[tr]), y[tr])
                aucs.append(roc_auc_score(y[te],
                            mdl.predict_proba(sc.transform(X[te]))[:, 1]))
            m = np.mean(aucs)
            if m > best["auc"]:
                best = dict(auc=m, C=float(C), gamma=float(gam))
    return best


# ── CV + full fit ───────────────────────────────────────────────────────────
def cv_and_fit(X, y, params, method, skf):
    n = len(y)
    oof_prob     = np.full(n, np.nan)
    fold_metrics = []

    for fold, (tr, te) in enumerate(skf.split(X, y)):
        prob_te = _fit_predict_fold(X, y, tr, te, params, method)
        oof_prob[te] = prob_te
        fm = calc_metrics(y[te], prob_te)
        fm["fold"] = fold
        fold_metrics.append(fm)

    full_info = _fit_full(X, y, params, method)
    return fold_metrics, oof_prob, full_info


def _fit_predict_fold(X, y, tr, te, params, method):
    if method == "glm":
        sc  = StandardScaler().fit(X[tr])
        mdl = LogisticRegression(C=np.inf, l1_ratio=0, solver="lbfgs", max_iter=5000)
        mdl.fit(sc.transform(X[tr]), y[tr])
        return mdl.predict_proba(sc.transform(X[te]))[:, 1]

    elif method == "glmnet":
        sc  = StandardScaler().fit(X[tr])
        mdl = _make_lr(params["C"], params["l1_ratio"])
        mdl.fit(sc.transform(X[tr]), y[tr])
        return mdl.predict_proba(sc.transform(X[te]))[:, 1]

    elif method == "xgboost":
        dtrain = xgb.DMatrix(X[tr], label=y[tr])
        dtest  = xgb.DMatrix(X[te])
        mdl = xgb.train(params["params"], dtrain, params["nrounds"],
                         verbose_eval=False)
        return mdl.predict(dtest)

    elif method == "gam":
        Xg_tr, Xg_te, _ = gam_transform(X[tr], X[te])
        sc  = StandardScaler().fit(Xg_tr)
        mdl = _make_lr(params["C"], params["l1_ratio"])
        mdl.fit(sc.transform(Xg_tr), y[tr])
        return mdl.predict_proba(sc.transform(Xg_te))[:, 1]

    elif method == "gbm":
        mdl = GradientBoostingClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=2, min_samples_leaf=10,
            loss="exponential", random_state=SEED)
        mdl.fit(X[tr], y[tr])
        return mdl.predict_proba(X[te])[:, 1]

    elif method == "svm":
        sc  = StandardScaler().fit(X[tr])
        mdl = SVC(C=params["C"], gamma=params["gamma"], kernel="rbf",
                  probability=True, random_state=SEED)
        mdl.fit(sc.transform(X[tr]), y[tr])
        return mdl.predict_proba(sc.transform(X[te]))[:, 1]


def _fit_full(X, y, params, method):
    """Refit on full data → model + predict_fn for SHAP."""
    info = {}

    if method == "glm":
        sc  = StandardScaler().fit(X)
        mdl = LogisticRegression(C=np.inf, l1_ratio=0, solver="lbfgs", max_iter=5000)
        mdl.fit(sc.transform(X), y)
        info["predict_fn"] = lambda Xn, _sc=sc, _m=mdl: \
            _m.predict_proba(_sc.transform(Xn))[:, 1]
        info["model"], info["scaler"] = mdl, sc
        info["etype"] = "linear"

    elif method == "glmnet":
        sc  = StandardScaler().fit(X)
        mdl = _make_lr(params["C"], params["l1_ratio"])
        mdl.fit(sc.transform(X), y)
        info["predict_fn"] = lambda Xn, _sc=sc, _m=mdl: \
            _m.predict_proba(_sc.transform(Xn))[:, 1]
        info["model"], info["scaler"] = mdl, sc
        info["etype"] = "linear"

    elif method == "xgboost":
        dtrain = xgb.DMatrix(X, label=y)
        mdl = xgb.train(params["params"], dtrain, params["nrounds"],
                         verbose_eval=False)
        info["predict_fn"] = lambda Xn, _m=mdl: _m.predict(xgb.DMatrix(Xn))
        info["model"] = mdl
        info["etype"] = "tree"

    elif method == "gam":
        Xg, sp = gam_transform(X)
        sc  = StandardScaler().fit(Xg)
        mdl = _make_lr(params["C"], params["l1_ratio"])
        mdl.fit(sc.transform(Xg), y)
        info["predict_fn"] = lambda Xn, _sp=sp, _sc=sc, _m=mdl: \
            _m.predict_proba(_sc.transform(
                np.hstack([_sp.transform(Xn[:, :n_cont]), Xn[:, n_cont:]])
            ))[:, 1]
        info["model"], info["scaler"], info["spline"] = mdl, sc, sp
        info["etype"] = "kernel"

    elif method == "gbm":
        mdl = GradientBoostingClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=2, min_samples_leaf=10,
            loss="exponential", random_state=SEED)
        mdl.fit(X, y)
        info["predict_fn"] = lambda Xn, _m=mdl: _m.predict_proba(Xn)[:, 1]
        info["model"] = mdl
        info["etype"] = "tree"

    elif method == "svm":
        sc  = StandardScaler().fit(X)
        mdl = SVC(C=params["C"], gamma=params["gamma"], kernel="rbf",
                  probability=True, random_state=SEED)
        mdl.fit(sc.transform(X), y)
        info["predict_fn"] = lambda Xn, _sc=sc, _m=mdl: \
            _m.predict_proba(_sc.transform(Xn))[:, 1]
        info["model"], info["scaler"] = mdl, sc
        info["etype"] = "kernel"

    return info


# ── SHAP ────────────────────────────────────────────────────────────────────
def compute_shap(X, full_info, method, bg_size=50, rng_seed=42):
    etype = full_info["etype"]

    if etype == "tree" and method == "xgboost":
        ex = shap.TreeExplainer(full_info["model"])
        sv = ex.shap_values(xgb.DMatrix(X))
        if isinstance(sv, list): sv = sv[1]

    elif etype == "tree" and method == "gbm":
        ex = shap.TreeExplainer(full_info["model"])
        sv = ex.shap_values(X)
        if isinstance(sv, list): sv = sv[1]

    elif etype == "linear":
        sc = full_info["scaler"]
        ex = shap.LinearExplainer(full_info["model"], sc.transform(X))
        sv = ex.shap_values(sc.transform(X))

    else:  # kernel (GAM, SVM)
        np.random.seed(rng_seed)  # deterministic per (imp, method)
        bg = shap.kmeans(X, min(bg_size, len(X)))
        ex = shap.KernelExplainer(full_info["predict_fn"], bg)
        sv = ex.shap_values(X, nsamples=200)

    return np.array(sv)


def aggregate_shap(shap_mat, feat_names_enc, cont_cols, cat_cols):
    """Sum SHAP over dummy columns → original feature level (keep sign)."""
    result = {}
    for i, c in enumerate(cont_cols):
        result[c] = shap_mat[:, i]
    nc = len(cont_cols)
    cat_enc = feat_names_enc[nc:]
    for cat in cat_cols:
        idx = [nc + j for j, nm in enumerate(cat_enc) if nm.startswith(cat + "_")]
        result[cat] = shap_mat[:, idx].sum(axis=1) if idx else np.zeros(shap_mat.shape[0])
    return pd.DataFrame(result)


# ═══════════════════════════════════════════════════════════════════════════
#  WORKER — one imputation
# ═══════════════════════════════════════════════════════════════════════════
def process_one_imputation(imp_i):
    """Run tuning + CV + SHAP for a single imputation. Returns a dict."""
    warnings.filterwarnings("ignore")          # re-apply in worker process
    print(f"\n{'~'*70}")
    print(f"  [worker] Imputation {imp_i}/{n_imp}")
    print(f"{'~'*70}", flush=True)

    df = pd.read_csv(INPUT_DIR / f"imp_{imp_i}.csv")
    X, y, X_df = encode_Xy(df)
    skf = StratifiedKFold(K, shuffle=True, random_state=SEED)

    # ── Tune ────────────────────────────────────────────────────────
    print(f"  [imp {imp_i}] Tuning glmnet...", flush=True)
    p_glmnet = tune_enet(X, y)

    print(f"  [imp {imp_i}] Tuning XGBoost...", flush=True)
    p_xgb = tune_xgb(X, y)

    print(f"  [imp {imp_i}] Tuning GBM...", flush=True)
    p_gbm = tune_gbm(X, y)

    print(f"  [imp {imp_i}] Tuning SVM...", flush=True)
    p_svm = tune_svm(X, y)

    # GAM: enet on spline basis
    print(f"  [imp {imp_i}] Tuning GAM (spline + enet)...", flush=True)
    Xg_full, _ = gam_transform(X)
    p_gam = tune_enet(Xg_full, y)

    best_params = dict(
        glm={}, glmnet=p_glmnet, xgboost=p_xgb, gam=p_gam,
        gbm=p_gbm, svm=p_svm)

    # Flatten best params for CSV
    row = {"imp": imp_i}
    for m, ps in best_params.items():
        if isinstance(ps, dict):
            for k, v in ps.items():
                if k != "params":
                    row[f"{m}_{k}"] = v
            if m == "xgboost" and "params" in ps:
                for k2, v2 in ps["params"].items():
                    row[f"xgb_{k2}"] = v2

    # Collect results for this imputation
    imp_cv_metrics  = []
    imp_cv_preds    = []
    imp_full_preds  = []
    imp_roc_curves  = []
    imp_shap_agg    = {}
    imp_shap_raw    = {}
    imp_shap_errors = []

    # ── CV + fit + SHAP per method ──────────────────────────────────
    for method in METHODS:
        fold_metrics, oof_prob, full_info = cv_and_fit(
            X, y, best_params[method], method, skf)

        # Fold-level metrics
        for fm in fold_metrics:
            fm.update(imp=imp_i, method=method)
            imp_cv_metrics.append(fm)

        # OOF predictions
        for idx in range(len(y)):
            imp_cv_preds.append(dict(
                imp=imp_i, method=method, idx=idx,
                y_true=int(y[idx]), y_prob=float(oof_prob[idx])))

        # ROC curve points
        fpr, tpr, _ = roc_curve(y, oof_prob)
        for fi, ti in zip(fpr, tpr):
            imp_roc_curves.append(dict(
                imp=imp_i, method=method, fpr=float(fi), tpr=float(ti)))

        # Full-data predictions
        full_prob = full_info["predict_fn"](X)
        for idx in range(len(y)):
            imp_full_preds.append(dict(
                imp=imp_i, method=method, idx=idx,
                y_true=int(y[idx]), y_prob=float(full_prob[idx])))

        # SHAP values
        try:
            method_idx = METHODS.index(method)
            shap_seed  = SEED + imp_i * 100 + method_idx
            sv_raw = compute_shap(X, full_info, method, rng_seed=shap_seed)
            sv_agg = aggregate_shap(sv_raw, feat_names_enc, cont_cols, cat_cols)
            sv_agg.insert(0, "imp", imp_i)
            imp_shap_agg[method] = sv_agg

            sv_raw_df = pd.DataFrame(sv_raw, columns=feat_names_enc)
            sv_raw_df.insert(0, "imp", imp_i)
            imp_shap_raw[method] = sv_raw_df
        except Exception as e:
            import traceback
            err_msg = f"[imp {imp_i}] SHAP FAILED for {method}: {e}\n{traceback.format_exc()}"
            print(err_msg, flush=True)
            imp_shap_errors.append(err_msg)

        print(f"  [imp {imp_i}] {method} done", flush=True)

    return dict(
        best_params=row,
        cv_metrics=imp_cv_metrics,
        cv_preds=imp_cv_preds,
        full_preds=imp_full_preds,
        roc_curves=imp_roc_curves,
        shap_agg=imp_shap_agg,
        shap_raw=imp_shap_raw,
        shap_errors=imp_shap_errors,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════
def main():
    t_global = time.time()

    print(f"\n  Dispatching {n_imp} imputations across {N_JOBS} workers...")
    print(f"  (each worker: tune 5 grids + CV/SHAP for {len(METHODS)} methods)\n",
          flush=True)

    # ── Parallel dispatch ───────────────────────────────────────────
    results = Parallel(n_jobs=N_JOBS, verbose=10)(
        delayed(process_one_imputation)(imp_i)
        for imp_i in range(1, n_imp + 1)
    )

    # ── Aggregate ───────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  Aggregating and saving results...")

    all_cv_metrics  = []
    all_cv_preds    = []
    all_full_preds  = []
    all_roc_curves  = []
    all_shap_agg    = {m: [] for m in METHODS}
    all_shap_raw    = {m: [] for m in METHODS}
    all_best_params = []

    for res in results:
        all_best_params.append(res["best_params"])
        all_cv_metrics.extend(res["cv_metrics"])
        all_cv_preds.extend(res["cv_preds"])
        all_full_preds.extend(res["full_preds"])
        all_roc_curves.extend(res["roc_curves"])
        for method in METHODS:
            if method in res["shap_agg"]:
                all_shap_agg[method].append(res["shap_agg"][method])
            if method in res["shap_raw"]:
                all_shap_raw[method].append(res["shap_raw"][method])

    # ── Report SHAP failures (visible even with parallel workers) ───
    all_shap_errors = []
    for res in results:
        all_shap_errors.extend(res.get("shap_errors", []))
    if all_shap_errors:
        print(f"\n  *** {len(all_shap_errors)} SHAP failure(s) ***")
        for err in all_shap_errors:
            print(err)
    else:
        print("\n  All SHAP computations succeeded.")

    # ── Save ────────────────────────────────────────────────────────
    pd.DataFrame(all_cv_metrics).to_csv(OUTPUT_DIR / "cv_metrics.csv", index=False)
    pd.DataFrame(all_cv_preds).to_csv(OUTPUT_DIR / "cv_preds.csv", index=False)
    pd.DataFrame(all_full_preds).to_csv(OUTPUT_DIR / "full_preds.csv", index=False)
    pd.DataFrame(all_roc_curves).to_csv(OUTPUT_DIR / "roc_curves.csv", index=False)
    pd.DataFrame(all_best_params).to_csv(OUTPUT_DIR / "best_params.csv", index=False)

    for method in METHODS:
        if all_shap_agg[method]:
            pd.concat(all_shap_agg[method]).to_csv(
                OUTPUT_DIR / f"shap_agg_{method}.csv", index=False)
        if all_shap_raw[method]:
            pd.concat(all_shap_raw[method]).to_csv(
                OUTPUT_DIR / f"shap_raw_{method}.csv", index=False)

    # Mean |SHAP| importance table (pooled over imputations)
    imp_rows = []
    for method in METHODS:
        if all_shap_agg[method]:
            combined = pd.concat(all_shap_agg[method]).drop(columns=["imp"])
            mean_abs = combined.abs().mean()
            for feat, val in mean_abs.items():
                imp_rows.append(dict(method=method, variable=feat, mean_abs_shap=val))
    if imp_rows:
        pd.DataFrame(imp_rows).to_csv(OUTPUT_DIR / "shap_importance.csv", index=False)

    # Encoded X (imp 1) for beeswarm in R
    X0, _, _ = encode_Xy(pd.read_csv(INPUT_DIR / "imp_1.csv"))
    pd.DataFrame(X0, columns=feat_names_enc).to_csv(
        OUTPUT_DIR / "X_encoded_imp1.csv", index=False)

    # Feature name mapping
    with open(OUTPUT_DIR / "feature_names.json", "w") as f:
        json.dump(dict(encoded=feat_names_enc,
                       original=cont_cols + cat_cols), f, indent=2)

    elapsed = time.time() - t_global
    m, s = divmod(int(elapsed), 60)
    h, m = divmod(m, 60)
    print(f"\n  Done. Total time: {h:02d}:{m:02d}:{s:02d}")
    print(f"  Results in: {OUTPUT_DIR.resolve()}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
