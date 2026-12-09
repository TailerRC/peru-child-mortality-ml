"""Modelos avanzados, ajuste por HHID y ensambles sobre E2, E3a y E3b (V5).

Corrección metodológica estricta:
  - Todo el preprocesamiento (imputación por mediana, moda, escalado y codificación
    categórica) está encapsulado DENTRO de un Pipeline en cada fold de
    RandomizedSearchCV (StratifiedGroupKFold por HHID).
  - Ningún fold de validación interna ni ENDES 2025 participa en el cálculo de la
    mediana, categorías o escalado.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datos_procesados"
RES_DIR = ROOT / "resultados"
RES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_NUM = [
    "orden_nacimiento",
    "intervalo_previo_meses",
    "edad_materna_al_nacer_meses",
    "hermanos_fallecidos_previos",
]
BASE_CAT = ["sexo", "parto_multiple", "es_primer_hijo", "lengua_materna"]

CTX_NUM = ["educacion_anios", "riqueza_indice"]
CTX_CAT = [
    "educacion_nivel",
    "riqueza_quintil",
    "region",
    "area",
    "departamento",
    "agua_fuente",
    "saneamiento_tipo",
    "tiene_electricidad",
    "material_piso",
    "material_pared",
    "material_techo",
    "combustible_cocina",
]

PERINATAL_CLEAN_NUM = ["peso_nacer_gramos"]
PERINATAL_CLEAN_CAT = ["lugar_parto", "cesarea", "bajo_peso_nacer"]
PERINATAL_FULL_NUM = ["controles_prenatales", "peso_nacer_gramos"]
PERINATAL_FULL_CAT = ["prenatal_medico", "lugar_parto", "cesarea", "bajo_peso_nacer"]


class FoldXGBClassifier(XGBClassifier):
    """Calcula scale_pos_weight exclusivamente con las etiquetas del fold de entrenamiento."""

    def fit(self, X, y, **kwargs):
        y_arr = np.asarray(y)
        n_pos = max(int((y_arr == 1).sum()), 1)
        n_neg = max(int((y_arr == 0).sum()), 1)
        self.set_params(scale_pos_weight=float(n_neg / n_pos))
        return super().fit(X, y, **kwargs)


class NativeTreePreprocessor(BaseEstimator, TransformerMixin):
    """Calcula medianas y categorías SOLO sobre el fold de entrenamiento."""

    def __init__(self, num_cols: list[str], cat_cols: list[str]) -> None:
        self.num_cols = num_cols
        self.cat_cols = cat_cols

    def fit(self, X: pd.DataFrame, y=None):
        self.medians_: dict[str, float] = {}
        for c in self.num_cols:
            self.medians_[c] = float(X[c].median())
        self.categories_: dict[str, pd.Index] = {}
        for c in self.cat_cols:
            s = X[c].fillna(-999).astype(str)
            self.categories_[c] = pd.Index(sorted(s.unique()))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[self.num_cols + self.cat_cols].copy()
        for c in self.num_cols:
            out[c] = out[c].fillna(self.medians_[c]).astype(float)
        for c in self.cat_cols:
            s = out[c].fillna(-999).astype(str)
            cats = self.categories_[c]
            s = s.where(s.isin(cats), other=np.nan)
            out[c] = pd.Categorical(s, categories=cats)
        return out


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 96) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.res1 = ResBlock(hidden, dropout=0.25)
        self.res2 = ResBlock(hidden, dropout=0.25)
        self.head = nn.Sequential(nn.BatchNorm1d(hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        pt = torch.exp(-bce_loss)
        alpha_t = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        return (alpha_t * ((1.0 - pt) ** self.gamma) * bce_loss).mean()


def train_tabular_resnet(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, epochs: int = 24) -> np.ndarray:
    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)

    n_pos = max(int((y_train == 1).sum()), 1)
    n_neg = max(int((y_train == 0).sum()), 1)
    w = np.where(y_train == 1, 1.0 / n_pos, 1.0 / n_neg)
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(y_train), replacement=True)
    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=256, sampler=sampler)

    model = TabularResNet(X_train.shape[1], hidden=96)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = FocalLoss(alpha=0.75, gamma=2.0)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X_eval, dtype=torch.float32))).numpy()


def top_k_metrics(y_true: np.ndarray, y_prob: np.ndarray, frac: float = 0.10) -> tuple[float, float, int, int]:
    k = max(int(np.ceil(len(y_true) * frac)), 1)
    idx = np.argsort(-y_prob)[:k]
    hits = int(y_true[idx].sum())
    return hits / max(int(y_true.sum()), 1), hits / k, k, hits


def bootstrap_ci_by_hhid(
    y_true: np.ndarray, y_prob: np.ndarray, weights: np.ndarray, hhids: np.ndarray, n_boot: int = 1000
) -> dict[str, list[float]]:
    rng = np.random.default_rng(SEED)
    _, inverse = np.unique(hhids, return_inverse=True)
    groups = [np.where(inverse == i)[0] for i in range(inverse.max() + 1)]
    n_groups = len(groups)

    aps, aucs, waucs = [], [], []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([groups[g] for g in sampled])
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        yp = y_prob[idx]
        aps.append(average_precision_score(yt, yp))
        aucs.append(roc_auc_score(yt, yp))
        waucs.append(roc_auc_score(yt, yp, sample_weight=weights[idx]))

    def ci(arr: list[float]) -> list[float]:
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    return {"ap_ci95": ci(aps), "roc_auc_ci95": ci(aucs), "wroc_auc_ci95": ci(waucs)}


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, weights: np.ndarray, hhids: np.ndarray) -> dict:
    ap = float(average_precision_score(y_true, y_prob))
    auc = float(roc_auc_score(y_true, y_prob))
    wauc = float(roc_auc_score(y_true, y_prob, sample_weight=weights))
    sens10, prec10, top10_alerts, top10_hits = top_k_metrics(y_true, y_prob, 0.10)
    pred05 = y_prob >= 0.5
    thr05_alerts = int(pred05.sum())
    thr05_hits = int(y_true[pred05].sum())
    cis = bootstrap_ci_by_hhid(y_true, y_prob, weights, hhids, n_boot=1000)
    return {
        "ap": round(ap, 4),
        "roc_auc": round(auc, 4),
        "wroc_auc": round(wauc, 4),
        "top10_sens": round(sens10, 4),
        "top10_prec": round(prec10, 4),
        "top10_alerts": top10_alerts,
        "top10_hits": top10_hits,
        "thr05_alerts": thr05_alerts,
        "thr05_hits": thr05_hits,
        **cis,
    }


def make_ordinal_pre(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )


def make_ohe_pre(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )


def run_advanced_experiment(
    name: str,
    train_csv: Path,
    ext_csv: Path,
    num_cols: list[str],
    cat_cols: list[str],
    only_bidx1: bool = False,
) -> dict:
    print(f"\n=== Experimento Avanzado (Imputación estricta por fold): {name} ===")
    df_tr = pd.read_csv(train_csv)
    df_ex = pd.read_csv(ext_csv)
    if only_bidx1:
        df_tr = df_tr[df_tr["BIDX"] == 1].reset_index(drop=True)
        df_ex = df_ex[df_ex["BIDX"] == 1].reset_index(drop=True)

    feat_cols = num_cols + cat_cols
    X_tr_raw = df_tr[feat_cols]
    X_ex_raw = df_ex[feat_cols]
    y_tr = df_tr["target"].to_numpy(dtype=int)
    y_ex = df_ex["target"].to_numpy(dtype=int)
    w_ex = df_ex["peso_muestral"].to_numpy(dtype=float)
    h_tr = df_tr["HHID"].astype(str).to_numpy()
    h_ex = df_ex["HHID"].astype(str).to_numpy()
    pos_w = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    cv = StratifiedGroupKFold(n_splits=4)
    splits = list(cv.split(X_tr_raw, y_tr, groups=h_tr))

    preds: dict[str, np.ndarray] = {}
    results: dict = {
        "n_train": int(len(df_tr)),
        "pos_train": int(y_tr.sum()),
        "n_ext": int(len(df_ex)),
        "pos_ext": int(y_ex.sum()),
        "fold_level_imputation": True,
        "models": {},
    }

    # --- 1. XGBoost Tuned (Pipeline: NativeTreePreprocessor + scale_pos_weight dentro de cada fold) ---
    xgb_pipe = Pipeline(
        [
            ("pre", NativeTreePreprocessor(num_cols, cat_cols)),
            (
                "clf",
                FoldXGBClassifier(
                    enable_categorical=True,
                    tree_method="hist",
                    eval_metric="aucpr",
                    n_jobs=-1,
                    random_state=SEED,
                ),
            ),
        ]
    )
    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        param_distributions={
            "clf__n_estimators": [150, 250, 400],
            "clf__learning_rate": [0.02, 0.03, 0.05],
            "clf__max_depth": [2, 3, 4],
            "clf__min_child_weight": [5, 10, 20],
            "clf__subsample": [0.7, 0.85, 1.0],
            "clf__colsample_bytree": [0.7, 0.85, 1.0],
            "clf__reg_alpha": [0.0, 0.5, 2.0],
            "clf__reg_lambda": [1.0, 3.0, 10.0],
        },
        n_iter=16,
        scoring="roc_auc",
        cv=splits,
        random_state=SEED,
        n_jobs=1,
    )
    xgb_search.fit(X_tr_raw, y_tr)
    preds["XGBoost_Tuned"] = xgb_search.best_estimator_.predict_proba(X_ex_raw)[:, 1]
    results["xgb_best_params"] = xgb_search.best_params_

    # --- 2. HistGradientBoosting Tuned (Pipeline dentro de cada fold) ---
    hgb_pipe = Pipeline(
        [
            ("pre", NativeTreePreprocessor(num_cols, cat_cols)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    categorical_features="from_dtype", class_weight="balanced", random_state=SEED
                ),
            ),
        ]
    )
    hgb_search = RandomizedSearchCV(
        hgb_pipe,
        param_distributions={
            "clf__max_iter": [150, 250, 350],
            "clf__learning_rate": [0.02, 0.04, 0.06],
            "clf__max_depth": [3, 4, 5, None],
            "clf__min_samples_leaf": [20, 40, 80],
            "clf__l2_regularization": [0.0, 1.0, 5.0],
        },
        n_iter=14,
        scoring="roc_auc",
        cv=splits,
        random_state=SEED,
        n_jobs=1,
    )
    hgb_search.fit(X_tr_raw, y_tr)
    preds["HistGB_Tuned"] = hgb_search.best_estimator_.predict_proba(X_ex_raw)[:, 1]
    results["hgb_best_params"] = hgb_search.best_params_

    # --- 3. RandomForest Tuned (Pipeline dentro de cada fold) ---
    rf_pipe = Pipeline(
        [
            ("pre", make_ordinal_pre(num_cols, cat_cols)),
            ("clf", RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)),
        ]
    )
    rf_search = RandomizedSearchCV(
        rf_pipe,
        param_distributions={
            "clf__n_estimators": [300, 500],
            "clf__max_depth": [6, 8, 12],
            "clf__min_samples_leaf": [5, 12, 25],
            "clf__max_features": ["sqrt", 0.5],
        },
        n_iter=8,
        scoring="roc_auc",
        cv=splits,
        random_state=SEED,
        n_jobs=1,
    )
    rf_search.fit(X_tr_raw, y_tr)
    preds["RandomForest_Tuned"] = rf_search.best_estimator_.predict_proba(X_ex_raw)[:, 1]

    # --- 4. ExtraTrees Tuned (Pipeline dentro de cada fold) ---
    et_pipe = Pipeline(
        [
            ("pre", make_ordinal_pre(num_cols, cat_cols)),
            ("clf", ExtraTreesClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)),
        ]
    )
    et_search = RandomizedSearchCV(
        et_pipe,
        param_distributions={
            "clf__n_estimators": [300, 500],
            "clf__max_depth": [6, 10, 14],
            "clf__min_samples_leaf": [5, 12, 25],
            "clf__max_features": ["sqrt", 0.5],
        },
        n_iter=8,
        scoring="roc_auc",
        cv=splits,
        random_state=SEED,
        n_jobs=1,
    )
    et_search.fit(X_tr_raw, y_tr)
    preds["ExtraTrees_Tuned"] = et_search.best_estimator_.predict_proba(X_ex_raw)[:, 1]

    # --- 5. LogisticRegression L2 Tuned (Pipeline dentro de cada fold) ---
    lr_pipe = Pipeline(
        [
            ("pre", make_ohe_pre(num_cols, cat_cols)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]
    )
    lr_search = RandomizedSearchCV(
        lr_pipe,
        param_distributions={"clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]},
        n_iter=6,
        scoring="roc_auc",
        cv=splits,
        random_state=SEED,
        n_jobs=1,
    )
    lr_search.fit(X_tr_raw, y_tr)
    preds["LogisticRegression_Tuned"] = lr_search.best_estimator_.predict_proba(X_ex_raw)[:, 1]

    # --- 6. TabularResNet (sin CV interna: ajusta preprocesador solo con df_tr) ---
    pre_dl = make_ohe_pre(num_cols, cat_cols)
    X_tr_ohe = pre_dl.fit_transform(X_tr_raw)
    X_ex_ohe = pre_dl.transform(X_ex_raw)
    preds["TabularResNet_Focal"] = train_tabular_resnet(
        X_tr_ohe.astype(np.float32), y_tr, X_ex_ohe.astype(np.float32), epochs=24
    )

    # --- 7. Rank-Ensemble ---
    ensemble_keys = ["XGBoost_Tuned", "HistGB_Tuned", "RandomForest_Tuned", "ExtraTrees_Tuned", "LogisticRegression_Tuned"]
    rank_matrix = np.vstack([rankdata(preds[k]) / len(y_ex) for k in ensemble_keys])
    preds["RankEnsemble_5Models"] = rank_matrix.mean(axis=0)

    for mname, p_ex in preds.items():
        metrics = evaluate_predictions(y_ex, p_ex, w_ex, h_ex)
        results["models"][mname] = metrics
        print(
            f"  {mname:25s} | Ext AP={metrics['ap']:.4f} | ROC-AUC={metrics['roc_auc']:.4f} "
            f"{metrics['roc_auc_ci95']} | wROC-AUC={metrics['wroc_auc']:.4f} | Top10%={metrics['top10_sens']:.3f}"
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-e2", action="store_true", help="Ejecuta solo E2 (2022-2024 -> 2025)")
    args = parser.parse_args()

    out_path = RES_DIR / "resultados_avanzados_v5.json"
    out: dict = json.loads(out_path.read_text(encoding="utf-8")) if (args.only_e2 and out_path.exists()) else {}

    out["E2_U5M_2022_2024_2025"] = run_advanced_experiment(
        "E2 (U5M 2022-2024 -> 2025 | 8 predictores al nacer)",
        DATA_DIR / "e2_train_2022_2024.csv",
        DATA_DIR / "e2_ext_2025.csv",
        BASE_NUM,
        BASE_CAT,
    )
    if not args.only_e2:
        out["E3a_Infantil_REC41_2024_2025"] = run_advanced_experiment(
            "E3a (Infantil <12m 2024 -> 2025 | REC41 sin M14/M2A)",
            DATA_DIR / "e3_train_2024.csv",
            DATA_DIR / "e3_ext_2025.csv",
            BASE_NUM + CTX_NUM + PERINATAL_CLEAN_NUM,
            BASE_CAT + CTX_CAT + PERINATAL_CLEAN_CAT,
        )
        out["E3b_Infantil_BIDX1_2024_2025"] = run_advanced_experiment(
            "E3b (Infantil <12m 2024 -> 2025 | Solo BIDX==1 con M14/M2A)",
            DATA_DIR / "e3_train_2024.csv",
            DATA_DIR / "e3_ext_2025.csv",
            BASE_NUM + CTX_NUM + PERINATAL_FULL_NUM,
            BASE_CAT + CTX_CAT + PERINATAL_FULL_CAT,
            only_bidx1=True,
        )

    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nGuardado en: {out_path}")


if __name__ == "__main__":
    main()
