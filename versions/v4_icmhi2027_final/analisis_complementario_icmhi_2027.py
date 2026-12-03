"""Análisis complementario rápido para ICMHI 2027 sobre la cohorte moderna 2022-2023 -> ENDES 2025.

Calcula sobre los modelos exactamente entrenados en evaluar_endes_2022_2025.py (conjunto birth_invariants):
1. Intervalos de confianza 95% por bootstrap agrupado por hogar (HHID, B=1000) en ENDES 2025
   (ROC-AUC, ROC-AUC ponderado, AP y sensibilidad en top 10% de riesgo), más diferencia pareada vs CNN1D.
2. Subcohorte estrictamente posterior en calendario (nacimientos 2019-2021 en ENDES 2025,
   posteriores a todos los nacimientos de desarrollo 2007-2018).
3. Calibración por deciles de riesgo y pendiente/intercepto de calibración (usando probabilidad calibrada
   y cruda) en ENDES 2025.
4. Explicabilidad: valores SHAP exactos de XGBoost (pred_contribs=True) e importancia por permutación
   en ENDES 2025.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
import xgboost as xgb

from evaluar_endes_2022_2025 import (
    DEV_PATH,
    EXT_PATH,
    FEATURE_SETS,
    SEED,
    TARGET,
    classical_candidates,
    fit_neural,
    make_preprocessor,
    neural_models,
    neural_scores,
    prepare_frame,
    split_development,
    top_k_threshold,
)

OUT_JSON = Path(__file__).resolve().parent / "resultados_mejoras_icmhi_2027.json"
N_BOOT = 1000


def cluster_bootstrap_metrics(y, scores_dict, weights, hhids, top10_thresholds, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    # Agrupar índices por HHID para muestreo por conglomerado de hogar
    hh_series = pd.Series(hhids)
    groups = [idx.to_numpy() for _, idx in hh_series.groupby(hh_series).groups.items()]
    n_groups = len(groups)

    boot = {m: {"roc_auc": [], "w_roc_auc": [], "ap": [], "top10_sens": []} for m in scores_dict}
    diffs_vs_cnn = {m: [] for m in scores_dict if m != "CNN1D"}

    for _ in range(n_boot):
        sampled = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([groups[g] for g in sampled])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        wb = weights[idx]
        aucs_iter = {}
        for m, sc in scores_dict.items():
            sb = sc[idx]
            auc_val = roc_auc_score(yb, sb)
            aucs_iter[m] = auc_val
            boot[m]["roc_auc"].append(auc_val)
            boot[m]["w_roc_auc"].append(roc_auc_score(yb, sb, sample_weight=wb))
            boot[m]["ap"].append(average_precision_score(yb, sb))
            pred_top = sb >= top10_thresholds[m]
            boot[m]["top10_sens"].append(float((pred_top & (yb == 1)).sum() / (yb == 1).sum()))
        for m in diffs_vs_cnn:
            diffs_vs_cnn[m].append(aucs_iter[m] - aucs_iter["CNN1D"])

    summary = {}
    for m, d in boot.items():
        summary[m] = {}
        for k, vals in d.items():
            arr = np.asarray(vals, dtype=float)
            summary[m][k] = {
                "ci95_low": float(np.quantile(arr, 0.025)),
                "ci95_high": float(np.quantile(arr, 0.975)),
            }
        if m in diffs_vs_cnn:
            darr = np.asarray(diffs_vs_cnn[m], dtype=float)
            p_two_sided = float(2.0 * min((darr <= 0).mean(), (darr >= 0).mean()))
            summary[m]["delta_auc_vs_cnn1d"] = {
                "mean": float(darr.mean()),
                "ci95_low": float(np.quantile(darr, 0.025)),
                "ci95_high": float(np.quantile(darr, 0.975)),
                "p_value": p_two_sided,
            }
    return summary


def calibration_analysis(y, scores):
    eps = 1e-6
    clipped = np.clip(scores, eps, 1.0 - eps)
    logit = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
    slope = float(cal.coef_[0, 0])
    intercept = float(cal.intercept_[0])

    # Riesgo observado por decil de score en ENDES 2025
    df_tmp = pd.DataFrame({"y": y, "score": scores})
    df_tmp["decile"] = pd.qcut(df_tmp["score"].rank(method="first"), 10, labels=list(range(1, 11)))
    deciles = []
    for dec, grp in df_tmp.groupby("decile", observed=True):
        deciles.append({
            "decile": int(dec),
            "births": int(len(grp)),
            "deaths": int(grp["y"].sum()),
            "observed_rate": float(grp["y"].mean()),
            "mean_score": float(grp["score"].mean()),
        })
    return {
        "logistic_calibration_slope": slope,
        "logistic_calibration_intercept": intercept,
        "deciles": deciles,
    }


def compute_xgb_shap_and_perm(xgb_model, pre, x_ext, y_ext, num_cols, cat_cols):
    # Nombres de features tras ColumnTransformer
    ohe = pre.named_transformers_["cat"].named_steps["onehotencoder"]
    cat_names = list(ohe.get_feature_names_out(cat_cols))
    feat_names = list(num_cols) + cat_names

    booster = xgb_model.get_booster()
    dmat = xgb.DMatrix(x_ext)
    contribs = booster.predict(dmat, pred_contribs=True)  # shape (n, p+1), última col = bias
    shap_vals = contribs[:, :-1]

    # Agrupar SHAP por variable original (sumando columnas one-hot de la misma variable)
    grouped_abs = {}
    for orig in num_cols:
        idx = feat_names.index(orig)
        grouped_abs[orig] = float(np.abs(shap_vals[:, idx]).mean())
    for orig in cat_cols:
        idxs = [i for i, n in enumerate(feat_names) if n.startswith(orig + "_")]
        grouped_abs[orig] = float(np.abs(shap_vals[:, idxs].sum(axis=1)).mean())

    # Importancia por permutación en ROC-AUC sobre ENDES 2025 (por variable original)
    rng = np.random.default_rng(SEED)
    base_auc = roc_auc_score(y_ext, xgb_model.predict_proba(x_ext)[:, 1])
    perm_imp = {}
    for orig in num_cols:
        idx = feat_names.index(orig)
        drops = []
        for _ in range(10):
            xp = x_ext.copy()
            xp[:, idx] = rng.permutation(xp[:, idx])
            drops.append(base_auc - roc_auc_score(y_ext, xgb_model.predict_proba(xp)[:, 1]))
        perm_imp[orig] = float(np.mean(drops))
    for orig in cat_cols:
        idxs = [i for i, n in enumerate(feat_names) if n.startswith(orig + "_")]
        drops = []
        for _ in range(10):
            xp = x_ext.copy()
            perm_rows = rng.permutation(len(xp))
            xp[:, idxs] = xp[perm_rows][:, idxs]
            drops.append(base_auc - roc_auc_score(y_ext, xgb_model.predict_proba(xp)[:, 1]))
        perm_imp[orig] = float(np.mean(drops))

    shap_sorted = sorted(grouped_abs.items(), key=lambda kv: kv[1], reverse=True)
    perm_sorted = sorted(perm_imp.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "mean_abs_shap_logodds": [{"feature": k, "value": v} for k, v in shap_sorted],
        "permutation_auc_drop_ext2025": [{"feature": k, "value": v} for k, v in perm_sorted],
    }


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    dev_df = pd.read_csv(DEV_PATH, dtype={"HHID": str, "CASEID": str})
    ext_df = pd.read_csv(EXT_PATH, dtype={"HHID": str, "CASEID": str})
    parts = split_development(dev_df)

    spec = FEATURE_SETS["birth_invariants"]
    num_cols, cat_cols = spec["numeric"], spec["categorical"]
    pre = make_preprocessor(num_cols, cat_cols)

    dev_X_df = prepare_frame(dev_df, num_cols, cat_cols)
    ext_X_df = prepare_frame(ext_df, num_cols, cat_cols)

    x_train = pre.fit_transform(dev_X_df.iloc[parts["train"]])
    x_val = pre.transform(dev_X_df.iloc[parts["validation"]])
    x_ext = pre.transform(ext_X_df)

    y_train = dev_df[TARGET].iloc[parts["train"]].to_numpy(dtype=int)
    y_val = dev_df[TARGET].iloc[parts["validation"]].to_numpy(dtype=int)
    y_ext = ext_df[TARGET].to_numpy(dtype=int)
    w_ext = ext_df["peso_muestral"].to_numpy(dtype=float)

    neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    models = {}
    for name, cands in classical_candidates(neg_pos_ratio).items():
        fitted = [c.fit(x_train, y_train) for c in cands]
        best = max(fitted, key=lambda m: average_precision_score(y_val, m.predict_proba(x_val)[:, 1]))
        models[name] = best

    nn_pos_weight = float(np.sqrt(neg_pos_ratio))
    for name, net in neural_models(x_train.shape[1]).items():
        fit_neural(net, x_train, y_train, x_val, y_val, pos_weight=nn_pos_weight)
        models[name] = net

    val_scores = {}
    ext_scores = {}
    top10_thrs = {}
    for name, model in models.items():
        fn = (
            (lambda x, m=model: neural_scores(m, x))
            if isinstance(model, nn.Module)
            else (lambda x, m=model: m.predict_proba(x)[:, 1])
        )
        val_scores[name] = fn(x_val)
        ext_scores[name] = fn(x_ext)
        top10_thrs[name] = top_k_threshold(val_scores[name], 0.10)

    print("1/3 Calculando bootstrap agrupado por hogar (B=1000)...", flush=True)
    boot_ci = cluster_bootstrap_metrics(
        y_ext, ext_scores, w_ext, ext_df["HHID"].to_numpy(), top10_thrs, n_boot=N_BOOT
    )

    print("2/3 Evaluando subcohorte estrictamente posterior (2019-2021)...", flush=True)
    post_mask = ext_df["nacimiento_anio"].to_numpy(dtype=int) >= 2019
    post_res = {
        "births": int(post_mask.sum()),
        "deaths": int(y_ext[post_mask].sum()),
        "prevalence": float(y_ext[post_mask].mean()),
        "models": {},
    }
    for name, sc in ext_scores.items():
        yp = y_ext[post_mask]
        sp = sc[post_mask]
        wp = w_ext[post_mask]
        pred_top = sp >= top10_thrs[name]
        post_res["models"][name] = {
            "average_precision": float(average_precision_score(yp, sp)),
            "roc_auc": float(roc_auc_score(yp, sp)),
            "weighted_roc_auc": float(roc_auc_score(yp, sp, sample_weight=wp)),
            "top10_sensitivity": float((pred_top & (yp == 1)).sum() / (yp == 1).sum()),
            "top10_precision": float((pred_top & (yp == 1)).sum() / pred_top.sum()) if pred_top.sum() else 0.0,
            "top10_tp": int((pred_top & (yp == 1)).sum()),
        }

    print("3/3 Calculando calibración y SHAP/permutación...", flush=True)
    cal_xgb = calibration_analysis(y_ext, ext_scores["XGBoost"])
    cal_hgb = calibration_analysis(y_ext, ext_scores["Histogram gradient boosting"])
    shap_xgb = compute_xgb_shap_and_perm(models["XGBoost"], pre, x_ext, y_ext, num_cols, cat_cols)

    output = {
        "n_bootstrap": N_BOOT,
        "bootstrap_ci95_ext2025": boot_ci,
        "strictly_prospective_2019_2021": post_res,
        "calibration_ext2025": {
            "XGBoost": cal_xgb,
            "Histogram gradient boosting": cal_hgb,
        },
        "explainability_xgb_ext2025": shap_xgb,
    }
    OUT_JSON.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(f"Guardado en {OUT_JSON}")


if __name__ == "__main__":
    main()
