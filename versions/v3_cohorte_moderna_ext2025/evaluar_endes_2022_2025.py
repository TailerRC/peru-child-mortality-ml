"""Entrena y evalúa 6 familias de modelos en ENDES 2022-2023 (ventana moderna 5-15 años)
con validación interna por hogar y validación externa temporal en ENDES 2025.

Correcciones respecto a evaluar_endes2023.py:
- Cohorte moderna (60 <= BEDAD < 180) sin nacimientos de los años 80/90.
- Sin SMOTE sobre variables tabulares/discretas.
- Codificación explícita de primogénito (predictor_es_primer_hijo) sin imputación ciega de B11.
- Sin doble ponderación en MLP/CNN1D (solo pos_weight en BCEWithLogitsLoss, sin WeightedRandomSampler).
- Evalúa dos conjuntos de predictores: estrictamente al nacer/invariantes y ampliado (+ contexto REC0111).
- Reporta métricas sin ponderar y ponderadas (peso_muestral), umbral F1 y tamizaje en top 10% de riesgo,
  tanto en test interno 2022-2023 como en validación externa ENDES 2025 (y subconjunto sin conglomerado compartido).
"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

SEED = 42
TARGET = "desenlace_antes_de_5"
DATA = Path(__file__).resolve().parent / "Data"
DEV_PATH = DATA / "endes_2022_2023_cohorte_moderna.csv"
EXT_PATH = DATA / "endes_2025_validacion_externa.csv"

FEATURE_SETS = {
    "birth_invariants": {
        "numeric": [
            "predictor_parto_multiple",
            "predictor_orden_nacimiento",
            "predictor_es_primer_hijo",
            "predictor_intervalo_previo_meses",
            "predictor_edad_materna_al_nacer_meses",
            "predictor_hermanos_fallecidos_previos",
        ],
        "categorical": [
            "predictor_sexo",
            "predictor_lengua_materna",
        ],
    },
    "birth_plus_context": {
        "numeric": [
            "predictor_parto_multiple",
            "predictor_orden_nacimiento",
            "predictor_es_primer_hijo",
            "predictor_intervalo_previo_meses",
            "predictor_edad_materna_al_nacer_meses",
            "predictor_hermanos_fallecidos_previos",
            "contexto_educacion_anios",
            "contexto_riqueza_indice",
        ],
        "categorical": [
            "predictor_sexo",
            "predictor_lengua_materna",
            "contexto_educacion_nivel",
            "contexto_riqueza_quintil",
            "contexto_region",
            "contexto_area",
            "contexto_departamento",
        ],
    },
}


def split_development(data: pd.DataFrame):
    y = data[TARGET].to_numpy(dtype=int)
    groups = data["HHID"]
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev_idx, test_idx = next(outer.split(data, y, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    tr_rel, val_rel = next(inner.split(data.iloc[dev_idx], y[dev_idx], groups.iloc[dev_idx]))
    parts = {"train": dev_idx[tr_rel], "validation": dev_idx[val_rel], "test": test_idx}

    seen = set()
    for idx in parts.values():
        hh = set(groups.iloc[idx])
        if hh & seen or len(np.unique(y[idx])) != 2:
            raise ValueError("Partición inválida: hogares compartidos o clase faltante")
        seen.update(hh)
    return parts


def prepare_frame(df: pd.DataFrame, numeric_cols, categorical_cols):
    out = df[numeric_cols + categorical_cols].copy()
    # Para primogénitos, el intervalo previo es 0 (acompañado del indicador predictor_es_primer_hijo).
    if "predictor_intervalo_previo_meses" in out.columns:
        out["predictor_intervalo_previo_meses"] = out["predictor_intervalo_previo_meses"].fillna(0.0)
    for col in categorical_cols:
        out[col] = out[col].astype("string").fillna("desconocido")
    return out


def make_preprocessor(numeric_cols, categorical_cols):
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric_cols),
        (
            "cat",
            make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
            categorical_cols,
        ),
    ])


def classical_candidates(neg_pos_ratio: float):
    return {
        "Logistic regression": [
            LogisticRegression(C=c, max_iter=1000, random_state=SEED)
            for c in (0.05, 0.2, 1.0)
        ] + [
            LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=SEED)
            for c in (0.05, 0.2, 1.0)
        ],
        "Random forest": [
            RandomForestClassifier(
                n_estimators=300,
                max_depth=depth,
                min_samples_leaf=leaf,
                class_weight="balanced_subsample",
                n_jobs=4,
                random_state=SEED,
            )
            for depth in (4, 8, 12)
            for leaf in (10, 25)
        ],
        "Histogram gradient boosting": [
            HistGradientBoostingClassifier(
                learning_rate=lr,
                max_depth=depth,
                min_samples_leaf=30,
                l2_regularization=1.0,
                max_iter=200,
                early_stopping=False,
                random_state=SEED,
            )
            for lr in (0.03, 0.05)
            for depth in (2, 4, 6)
        ],
        "XGBoost": [
            XGBClassifier(
                n_estimators=300,
                learning_rate=lr,
                max_depth=depth,
                min_child_weight=10,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                scale_pos_weight=spw,
                eval_metric="logloss",
                n_jobs=4,
                random_state=SEED,
            )
            for lr in (0.03, 0.05)
            for depth in (2, 4)
            for spw in (1.0, round(np.sqrt(neg_pos_ratio), 2))
        ],
    }


def neural_models(input_size: int):
    return {
        "MLP": nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        ),
        "CNN1D": nn.Sequential(
            nn.Unflatten(dim=1, unflattened_size=(1, input_size)),
            nn.Conv1d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        ),
    }


@torch.inference_mode()
def neural_scores(model: nn.Module, x: np.ndarray):
    model.eval()
    logits = model(torch.as_tensor(x, dtype=torch.float32)).squeeze(-1)
    return torch.sigmoid(logits).numpy()


def fit_neural(model: nn.Module, x_tr, y_tr, x_val, y_val, pos_weight: float):
    torch.manual_seed(SEED)
    ds = TensorDataset(
        torch.as_tensor(x_tr, dtype=torch.float32),
        torch.as_tensor(y_tr, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

    best_ap = -1.0
    best_epoch = 1
    best_state = None
    for epoch in range(1, 41):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx).squeeze(-1), by)
            loss.backward()
            optimizer.step()
        val_ap = average_precision_score(y_val, neural_scores(model, x_val))
        if val_ap > best_ap:
            best_ap = val_ap
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 6:
            break
    model.load_state_dict(best_state)
    return best_epoch


def f1_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    num = 2 * precision[:-1] * recall[:-1]
    den = precision[:-1] + recall[:-1]
    f1 = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def top_k_threshold(scores, fraction=0.10):
    return float(np.quantile(scores, 1.0 - fraction))


def evaluate_scores(y, scores, thr_f1, thr_top10, sample_weight=None):
    def at_thr(thr):
        pred = (scores >= thr).astype(int)
        tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        alert_rate = (tp + fp) / len(y)
        return {
            "threshold": thr,
            "alert_rate": alert_rate,
            "precision": prec,
            "sensitivity": sens,
            "specificity": spec,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

    res = {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier_score": float(brier_score_loss(y, np.clip(scores, 0.0, 1.0))),
        "at_val_f1": at_thr(thr_f1),
        "at_val_top10pct": at_thr(thr_top10),
    }
    if sample_weight is not None:
        res["weighted_average_precision"] = float(
            average_precision_score(y, scores, sample_weight=sample_weight)
        )
        res["weighted_roc_auc"] = float(
            roc_auc_score(y, scores, sample_weight=sample_weight)
        )
    return res


def run_experiment(dev_df, ext_df, parts, feature_name, spec):
    num_cols = spec["numeric"]
    cat_cols = spec["categorical"]
    pre = make_preprocessor(num_cols, cat_cols)

    dev_X_df = prepare_frame(dev_df, num_cols, cat_cols)
    ext_X_df = prepare_frame(ext_df, num_cols, cat_cols)

    x_train = pre.fit_transform(dev_X_df.iloc[parts["train"]])
    x_val = pre.transform(dev_X_df.iloc[parts["validation"]])
    x_test = pre.transform(dev_X_df.iloc[parts["test"]])
    x_ext = pre.transform(ext_X_df)

    y_train = dev_df[TARGET].iloc[parts["train"]].to_numpy(dtype=int)
    y_val = dev_df[TARGET].iloc[parts["validation"]].to_numpy(dtype=int)
    y_test = dev_df[TARGET].iloc[parts["test"]].to_numpy(dtype=int)
    y_ext = ext_df[TARGET].to_numpy(dtype=int)

    w_test = dev_df["peso_muestral"].iloc[parts["test"]].to_numpy(dtype=float)
    w_ext = ext_df["peso_muestral"].to_numpy(dtype=float)
    strict_mask = ext_df["conglomerado_compartido_con_dev"].to_numpy(dtype=int) == 0

    neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    models = {}
    for name, cands in classical_candidates(neg_pos_ratio).items():
        fitted = [c.fit(x_train, y_train) for c in cands]
        best = max(fitted, key=lambda m: average_precision_score(y_val, m.predict_proba(x_val)[:, 1]))
        params = {
            k: ("NaN" if isinstance(v, float) and np.isnan(v) else v)
            for k, v in best.get_params().items()
        }
        models[name] = (best, params)
        print(f"[{feature_name}] {name}: val AP = {average_precision_score(y_val, best.predict_proba(x_val)[:, 1]):.4f}", flush=True)

    # Redes neuronales sin doble ponderación (pos_weight moderado = sqrt(neg/pos), sin WeightedRandomSampler)
    nn_pos_weight = float(np.sqrt(neg_pos_ratio))
    for name, net in neural_models(x_train.shape[1]).items():
        epoch = fit_neural(net, x_train, y_train, x_val, y_val, pos_weight=nn_pos_weight)
        models[name] = (net, {"epoch": epoch, "lr": 1e-3, "pos_weight": round(nn_pos_weight, 3)})
        print(f"[{feature_name}] {name}: val AP = {average_precision_score(y_val, neural_scores(net, x_val)):.4f}", flush=True)

    out_models = {}
    for name, (model, params) in models.items():
        score_fn = (
            (lambda x, m=model: neural_scores(m, x))
            if isinstance(model, nn.Module)
            else (lambda x, m=model: m.predict_proba(x)[:, 1])
        )
        s_val = score_fn(x_val)
        s_test = score_fn(x_test)
        s_ext = score_fn(x_ext)

        thr_f1 = f1_threshold(y_val, s_val)
        thr_top10 = top_k_threshold(s_val, 0.10)

        out_models[name] = {
            "settings": params,
            "validation": evaluate_scores(y_val, s_val, thr_f1, thr_top10),
            "internal_test_2022_2023": evaluate_scores(y_test, s_test, thr_f1, thr_top10, sample_weight=w_test),
            "external_test_2025": evaluate_scores(y_ext, s_ext, thr_f1, thr_top10, sample_weight=w_ext),
            "external_test_2025_no_shared_clusters": evaluate_scores(
                y_ext[strict_mask], s_ext[strict_mask], thr_f1, thr_top10, sample_weight=w_ext[strict_mask]
            ),
        }

    selected = max(out_models, key=lambda m: out_models[m]["validation"]["average_precision"])
    return {
        "predictors": num_cols + cat_cols,
        "encoded_features": int(x_train.shape[1]),
        "validation_selected_model": selected,
        "models": out_models,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "resultados_endes_2022_2025.json",
    )
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    dev_df = pd.read_csv(DEV_PATH, dtype={"HHID": str, "CASEID": str})
    ext_df = pd.read_csv(EXT_PATH, dtype={"HHID": str, "CASEID": str})
    assert len(set(dev_df["HHID"]) & set(ext_df["HHID"])) == 0, "HHID compartido entre dev y ext"

    parts = split_development(dev_df)
    summary = {
        "seed": SEED,
        "window_months": [60, 180],
        "target": TARGET,
        "packages": {
            pkg: version(pkg)
            for pkg in ("numpy", "pandas", "scikit-learn", "torch", "xgboost")
        },
        "cohorts": {
            "development_2022_2023": {
                name: {
                    "births": int(len(idx)),
                    "deaths": int(dev_df[TARGET].iloc[idx].sum()),
                    "prevalence": float(dev_df[TARGET].iloc[idx].mean()),
                    "households": int(dev_df["HHID"].iloc[idx].nunique()),
                }
                for name, idx in parts.items()
            },
            "external_2025": {
                "births": int(len(ext_df)),
                "deaths": int(ext_df[TARGET].sum()),
                "prevalence": float(ext_df[TARGET].mean()),
                "households": int(ext_df["HHID"].nunique()),
                "no_shared_clusters_births": int((ext_df["conglomerado_compartido_con_dev"] == 0).sum()),
                "no_shared_clusters_deaths": int(
                    ext_df.loc[ext_df["conglomerado_compartido_con_dev"] == 0, TARGET].sum()
                ),
            },
        },
        "experiments": {},
    }

    for feat_name, spec in FEATURE_SETS.items():
        summary["experiments"][feat_name] = run_experiment(dev_df, ext_df, parts, feat_name, spec)

    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"Resultados guardados en {args.output}")


if __name__ == "__main__":
    main()
