"""Entrena y evalúa modelos ML y DL en E1, E2 y E3 (validación externa ENDES 2025).

Compara en igualdad de condiciones:
  - LogisticRegression, RandomForest, HistGradientBoosting, XGBoost
  - PyTorch MLP y CNN1D (con WeightedRandomSampler, sin doble ponderación)

Calcula sobre validación externa 2025:
  - PR-AUC, ROC-AUC, wROC-AUC (ponderado por V005)
  - IC 95 % por bootstrap de hogares (B = 1000)
  - Sensibilidad y Precisión en el Top 10 % de riesgo
  - Pendiente de calibración y mortalidad en Decil 10 vs Decil 1
  - Importancia por permutación del mejor modelo basado en árboles
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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


class TabularMLP(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TabularCNN1D(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.unsqueeze(1))
        return self.head(h).squeeze(-1)


def train_pytorch_model(
    model_cls: type[nn.Module],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    epochs: int = 20,
    batch_size: int = 256,
) -> np.ndarray:
    """Entrena MLP o CNN1D con WeightedRandomSampler (sin doble ponderación en loss)."""
    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)

    n_pos = max(int((y_train == 1).sum()), 1)
    n_neg = max(int((y_train == 0).sum()), 1)
    sample_weights = np.where(y_train == 1, 1.0 / n_pos, 1.0 / n_neg)
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(y_train),
        replacement=True,
    )
    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=batch_size, sampler=sampler)

    model = model_cls(X_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits_ev = model(torch.tensor(X_eval, dtype=torch.float32))
        probs = torch.sigmoid(logits_ev).numpy()
    return probs


def build_preprocessor(num_cols: list[str], cat_cols: list[str], dense_ohe: bool = True) -> ColumnTransformer:
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_ohe)),
        ]
    )
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])


def top_k_metrics(y_true: np.ndarray, y_prob: np.ndarray, frac: float = 0.10) -> tuple[float, float]:
    k = max(int(np.ceil(len(y_true) * frac)), 1)
    idx = np.argsort(-y_prob)[:k]
    hits = int(y_true[idx].sum())
    total_pos = max(int(y_true.sum()), 1)
    return hits / total_pos, hits / k


def calibration_stats(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float, float]:
    eps = 1e-6
    p = np.clip(y_prob, eps, 1 - eps)
    logits = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(logits, y_true)
    slope = float(lr.coef_[0][0])

    deciles = pd.qcut(p, 10, labels=False, duplicates="drop")
    d_min = float(y_true[deciles == deciles.min()].mean())
    d_max = float(y_true[deciles == deciles.max()].mean())
    return slope, d_min, d_max


def bootstrap_ci_by_hhid(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    weights: np.ndarray,
    hhids: np.ndarray,
    n_boot: int = 1000,
) -> dict[str, list[float]]:
    """Bootstrap clusterizado por hogar HHID (B = 1000)."""
    rng = np.random.default_rng(SEED)
    unique_h, inverse = np.unique(hhids, return_inverse=True)
    groups: list[np.ndarray] = [np.where(inverse == i)[0] for i in range(len(unique_h))]
    n_groups = len(groups)

    aps, aucs, waucs = [], [], []
    for _ in range(n_boot):
        sampled_g = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([groups[g] for g in sampled_g])
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        yp = y_prob[idx]
        yw = weights[idx]
        aps.append(average_precision_score(yt, yp))
        aucs.append(roc_auc_score(yt, yp))
        waucs.append(roc_auc_score(yt, yp, sample_weight=yw))

    def ci(arr: list[float]) -> list[float]:
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    return {"ap_ci95": ci(aps), "roc_auc_ci95": ci(aucs), "wroc_auc_ci95": ci(waucs)}


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    weights: np.ndarray,
    hhids: np.ndarray,
) -> dict:
    ap = float(average_precision_score(y_true, y_prob))
    auc = float(roc_auc_score(y_true, y_prob))
    wauc = float(roc_auc_score(y_true, y_prob, sample_weight=weights))
    sens10, prec10 = top_k_metrics(y_true, y_prob, 0.10)
    slope, d1, d10 = calibration_stats(y_true, y_prob)
    cis = bootstrap_ci_by_hhid(y_true, y_prob, weights, hhids, n_boot=1000)
    return {
        "ap": round(ap, 4),
        "roc_auc": round(auc, 4),
        "wroc_auc": round(wauc, 4),
        "top10_sens": round(sens10, 4),
        "top10_prec": round(prec10, 4),
        "cal_slope": round(slope, 4),
        "decil1_obs": round(d1, 4),
        "decil10_obs": round(d10, 4),
        **cis,
    }


def run_experiment(
    name: str,
    train_csv: Path,
    ext_csv: Path,
    num_cols: list[str],
    cat_cols: list[str],
    only_bidx1: bool = False,
) -> dict:
    print(f"\n=== Ejecutando experimento: {name} ===")
    df_tr = pd.read_csv(train_csv)
    df_ex = pd.read_csv(ext_csv)
    if only_bidx1:
        df_tr = df_tr[df_tr["BIDX"] == 1].reset_index(drop=True)
        df_ex = df_ex[df_ex["BIDX"] == 1].reset_index(drop=True)

    feat_cols = num_cols + cat_cols
    X_tr_raw = df_tr[feat_cols]
    y_tr = df_tr["target"].to_numpy(dtype=int)
    X_ex_raw = df_ex[feat_cols]
    y_ex = df_ex["target"].to_numpy(dtype=int)
    w_ex = df_ex["peso_muestral"].to_numpy(dtype=float)
    h_ex = df_ex["HHID"].astype(str).to_numpy()
    h_tr = df_tr["HHID"].astype(str).to_numpy()

    # Validación cruzada interna agrupada por HHID para estimar AP en desarrollo
    sgkf = StratifiedGroupKFold(n_splits=5)
    pos_w = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    pre = build_preprocessor(num_cols, cat_cols, dense_ohe=True)
    X_tr = pre.fit_transform(X_tr_raw)
    X_ex = pre.transform(X_ex_raw)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=10, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.05, max_depth=5, min_samples_leaf=30, class_weight="balanced", random_state=SEED
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.04,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_w,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=SEED,
        ),
    }

    results: dict = {
        "n_train": int(len(df_tr)),
        "pos_train": int(y_tr.sum()),
        "n_ext": int(len(df_ex)),
        "pos_ext": int(y_ex.sum()),
        "models": {},
    }

    best_tree_name = None
    best_tree_auc = -1.0
    best_tree_model = None

    for mname, clf in models.items():
        # CV AP rápido en desarrollo
        cv_aps = []
        for tr_i, va_i in sgkf.split(X_tr_raw, y_tr, groups=h_tr):
            pre_cv = build_preprocessor(num_cols, cat_cols, dense_ohe=True)
            X_cv_tr = pre_cv.fit_transform(X_tr_raw.iloc[tr_i])
            X_cv_va = pre_cv.transform(X_tr_raw.iloc[va_i])
            clf_cv = models[mname].__class__(**clf.get_params())
            clf_cv.fit(X_cv_tr, y_tr[tr_i])
            p_va = clf_cv.predict_proba(X_cv_va)[:, 1]
            cv_aps.append(average_precision_score(y_tr[va_i], p_va))

        clf.fit(X_tr, y_tr)
        p_ex = clf.predict_proba(X_ex)[:, 1]
        metrics = evaluate_predictions(y_ex, p_ex, w_ex, h_ex)
        metrics["cv_ap_mean"] = round(float(np.mean(cv_aps)), 4)
        results["models"][mname] = metrics
        print(
            f"  {mname:22s} | CV AP={metrics['cv_ap_mean']:.4f} | Ext AP={metrics['ap']:.4f} "
            f"| ROC-AUC={metrics['roc_auc']:.4f} | wROC-AUC={metrics['wroc_auc']:.4f} | Top10% Sens={metrics['top10_sens']:.3f}"
        )

        if mname in {"HistGradientBoosting", "XGBoost", "RandomForest"} and metrics["roc_auc"] > best_tree_auc:
            best_tree_auc = metrics["roc_auc"]
            best_tree_name = mname
            best_tree_model = clf

    # Deep Learning (MLP y CNN1D)
    for dl_name, dl_cls in [("MLP", TabularMLP), ("CNN1D", TabularCNN1D)]:
        p_ex = train_pytorch_model(dl_cls, X_tr.astype(np.float32), y_tr, X_ex.astype(np.float32), epochs=20)
        metrics = evaluate_predictions(y_ex, p_ex, w_ex, h_ex)
        results["models"][dl_name] = metrics
        print(
            f"  {dl_name:22s} | Ext AP={metrics['ap']:.4f} | ROC-AUC={metrics['roc_auc']:.4f} "
            f"| wROC-AUC={metrics['wroc_auc']:.4f} | Top10% Sens={metrics['top10_sens']:.3f}"
        )

    # Importancia por permutación sobre el mejor modelo de árboles (agrupado a nivel de feature transformada)
    if best_tree_model is not None:
        pipe_full = Pipeline([("pre", pre), ("clf", best_tree_model)])
        perm = permutation_importance(
            pipe_full, X_ex_raw, y_ex, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1
        )
        imp_list = [
            {"feature": feat_cols[i], "roc_auc_drop": round(float(perm.importances_mean[i]), 5)}
            for i in np.argsort(-perm.importances_mean)[:10]
        ]
        results["top_features_permutation"] = {"model": best_tree_name, "features": imp_list}

    return results


def main() -> None:
    all_results: dict = {}

    all_results["E1_base_nacer_2024_2025"] = run_experiment(
        "E1 (Solo 2024 -> 2025 | 8 predictores al nacer)",
        DATA_DIR / "e1_train_2024.csv",
        DATA_DIR / "e1_ext_2025.csv",
        BASE_NUM,
        BASE_CAT,
    )
    all_results["E1_completo_hogar_2024_2025"] = run_experiment(
        "E1 (Solo 2024 -> 2025 | + Contexto REC0111 + Hogar RECH0/RECH23)",
        DATA_DIR / "e1_train_2024.csv",
        DATA_DIR / "e1_ext_2025.csv",
        BASE_NUM + CTX_NUM,
        BASE_CAT + CTX_CAT,
    )
    all_results["E2_base_nacer_2022_2024_2025"] = run_experiment(
        "E2 (Pool 2022-2024 -> 2025 | 8 predictores al nacer)",
        DATA_DIR / "e2_train_2022_2024.csv",
        DATA_DIR / "e2_ext_2025.csv",
        BASE_NUM,
        BASE_CAT,
    )
    all_results["E2_completo_hogar_2022_2024_2025"] = run_experiment(
        "E2 (Pool 2022-2024 -> 2025 | + Contexto REC0111 + Hogar RECH0/RECH23)",
        DATA_DIR / "e2_train_2022_2024.csv",
        DATA_DIR / "e2_ext_2025.csv",
        BASE_NUM + CTX_NUM,
        BASE_CAT + CTX_CAT,
    )
    all_results["E3_perinatal_sin_m14_2024_2025"] = run_experiment(
        "E3a (Infantil <12m 2024 -> 2025 | REC41 sin M14/M2A)",
        DATA_DIR / "e3_train_2024.csv",
        DATA_DIR / "e3_ext_2025.csv",
        BASE_NUM + CTX_NUM + PERINATAL_CLEAN_NUM,
        BASE_CAT + CTX_CAT + PERINATAL_CLEAN_CAT,
    )
    all_results["E3_perinatal_bidx1_2024_2025"] = run_experiment(
        "E3b (Infantil <12m 2024 -> 2025 | Solo BIDX==1 con M14/M2A completos)",
        DATA_DIR / "e3_train_2024.csv",
        DATA_DIR / "e3_ext_2025.csv",
        BASE_NUM + CTX_NUM + PERINATAL_FULL_NUM,
        BASE_CAT + CTX_CAT + PERINATAL_FULL_CAT,
        only_bidx1=True,
    )

    out_path = RES_DIR / "resultados_comparativos_v5.json"
    out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTodos los resultados guardados en: {out_path}")


if __name__ == "__main__":
    main()
