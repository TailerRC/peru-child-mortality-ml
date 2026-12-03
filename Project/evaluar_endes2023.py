"""Compare the original model families for death before age five using ENDES 2023."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from xgboost import XGBClassifier


SEED = 42
TARGET = "desenlace_antes_de_5"
CATEGORICAL = ["predictor_sexo"]
NUMERIC = [
    "predictor_parto_multiple",
    "predictor_orden_nacimiento",
    "predictor_intervalo_previo_meses",
    "predictor_edad_materna_al_nacer_meses",
]
COHORT = Path(__file__).resolve().parent / "Data" / "endes2023_cohorte_corregida.csv"


def split_cohort(data):
    y = data[TARGET]
    groups = data["HHID"]
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    development, test = next(outer.split(data, y, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    train, validation = next(inner.split(data.iloc[development], y.iloc[development], groups.iloc[development]))
    partitions = {"train": development[train], "validation": development[validation], "test": test}

    seen = set()
    for indices in partitions.values():
        households = set(groups.iloc[indices])
        if households & seen or y.iloc[indices].nunique() != 2:
            raise ValueError("Each partition needs both outcomes and its own households")
        seen.update(households)
    if len(np.unique(np.concatenate(list(partitions.values())))) != len(data):
        raise ValueError("Partition does not cover the full sample")
    return partitions


def classical_candidates():
    return {
        "Logistic regression": [
            LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=SEED)
            for c in (0.1, 1, 10)
        ],
        "Random forest": [
            RandomForestClassifier(n_estimators=200, max_depth=depth, class_weight="balanced",
                                   n_jobs=4, random_state=SEED)
            for depth in (3, 7, 12)
        ],
        "Histogram gradient boosting": [
            HistGradientBoostingClassifier(learning_rate=0.05, max_depth=depth, max_iter=150,
                                           early_stopping=False, random_state=SEED)
            for depth in (2, 4, 7)
        ],
        "XGBoost": [
            XGBClassifier(n_estimators=400, learning_rate=0.04427101748563208, max_depth=depth,
                          subsample=0.826442334652943, eval_metric="logloss",
                          n_jobs=4, random_state=SEED)
            for depth in (2, 4, 7)
        ],
    }


def neural_models(input_size):
    return {
        "MLP": nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2),
        ),
        "CNN1D": nn.Sequential(
            nn.Unflatten(dim=1, unflattened_size=(1, input_size)),
            nn.Conv1d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(32, 2),
        ),
    }


@torch.inference_mode()
def neural_scores(model, x):
    model.eval()
    x = torch.as_tensor(x, dtype=torch.float32)
    return torch.softmax(model(x), dim=1)[:, 1].numpy()


def fit_neural(model, x, y, validation_x, validation_y):
    torch.manual_seed(SEED)
    training = TensorDataset(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y))
    counts = np.bincount(y)
    sampler = WeightedRandomSampler(1 / counts[y], len(y), replacement=True,
                                    generator=torch.Generator().manual_seed(SEED))
    loader = DataLoader(training, batch_size=64, sampler=sampler)
    loss = nn.CrossEntropyLoss(weight=torch.tensor([1, counts[0] / counts[1]], dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_ap = -1
    for epoch in range(1, 51):
        model.train()
        for batch, labels in loader:
            optimizer.zero_grad()
            loss(model(batch), labels).backward()
            optimizer.step()
        ap = average_precision_score(validation_y, neural_scores(model, validation_x))
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= 5:
            break
    model.load_state_dict(best_state)
    return best_epoch


def validation_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    numerator = 2 * precision[:-1] * recall[:-1]
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    # Prefer the higher cutoff when validation F1 ties.
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate_scores(y, scores, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel())
    return {
        "average_precision": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "true_negatives": tn, "false_positives": fp, "false_negatives": fn, "true_positives": tp,
    }


def run(output):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    data = pd.read_csv(COHORT, dtype={"HHID": str})
    data = data.loc[data["meses_desde_nacimiento_hasta_encuesta"].ge(60)].reset_index(drop=True)
    if data["HHID"].isna().any() or not data[TARGET].isin([0, 1]).all():
        raise ValueError("Every eligible birth needs a household and a binary outcome")
    parts = split_cohort(data)
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CATEGORICAL),
    ])
    # Fit preprocessing and oversampling on the training partition.
    x_train = preprocess.fit_transform(data.iloc[parts["train"]])
    x_val = preprocess.transform(data.iloc[parts["validation"]])
    labels = {name: data[TARGET].iloc[indices].to_numpy(dtype=int) for name, indices in parts.items()}
    y_train, y_val = labels["train"], labels["validation"]
    balanced_x, balanced_y = SMOTE(random_state=SEED).fit_resample(x_train, y_train)

    models = {}
    for name, candidates in classical_candidates().items():
        fitted = [candidate.fit(balanced_x, balanced_y) for candidate in candidates]
        model = max(fitted, key=lambda candidate: average_precision_score(y_val, candidate.predict_proba(x_val)[:, 1]))
        # XGBoost's default NaN missing-value marker needs a JSON-safe representation.
        settings = {
            key: "NaN" if isinstance(value, float) and np.isnan(value) else value
            for key, value in model.get_params().items()
        }
        models[name] = (model, settings)
        print(f"{name}: validation AP {average_precision_score(y_val, model.predict_proba(x_val)[:, 1]):.4f}", flush=True)
    for name, model in neural_models(x_train.shape[1]).items():
        epoch = fit_neural(model, x_train, y_train, x_val, y_val)
        models[name] = (model, {"epoch": epoch, "learning_rate": 0.001})
        print(f"{name}: validation AP {average_precision_score(y_val, neural_scores(model, x_val)):.4f}", flush=True)

    metrics = {}
    score_functions = {}
    for name, (model, settings) in models.items():
        if isinstance(model, nn.Module):
            score_functions[name] = lambda x, model=model: neural_scores(model, x)
        else:
            score_functions[name] = lambda x, model=model: model.predict_proba(x)[:, 1]
        scores = score_functions[name](x_val)
        threshold = validation_threshold(y_val, scores)
        metrics[name] = {
            "settings": settings,
            "threshold": threshold,
            "validation": evaluate_scores(y_val, scores, threshold),
        }
    selected = max(metrics, key=lambda name: metrics[name]["validation"]["average_precision"])
    x_test = preprocess.transform(data.iloc[parts["test"]])
    for name, result in metrics.items():
        result["test"] = evaluate_scores(labels["test"], score_functions[name](x_test), result["threshold"])

    summary = {
        "seed": SEED, "target": TARGET, "positive_class": "death before 60 months",
        "prediction_time": "birth", "predictors": NUMERIC + CATEGORICAL,
        "packages": {package: version(package) for package in
                     ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "torch", "xgboost")},
        "validation_selected_model": selected,
        "partitions": {name: {"births": len(indices), "deaths": int(labels[name].sum()),
                              "households": int(data["HHID"].iloc[indices].nunique())}
                       for name, indices in parts.items()},
        "models": metrics,
    }
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="JSON path for the evaluation results")
    run(parser.parse_args().output)
