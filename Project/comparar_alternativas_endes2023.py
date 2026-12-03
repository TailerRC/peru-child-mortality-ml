"""Paired exploratory comparisons on the previously evaluated household split."""

import json

import numpy as np
import pandas as pd
from sklearn.base import clone

from evaluar_endes2023 import (
    COHORT, SEED, TARGET, NUMERIC, CATEGORICAL, ColumnTransformer, OneHotEncoder,
    SimpleImputer, StandardScaler, make_pipeline, SMOTE, classical_candidates,
    average_precision_score, evaluate_scores, split_cohort, validation_threshold,
)

DIRECTORY = COHORT.parent.parent
BIRTH = "nacimiento_cmc"
AGE = "edad_al_fallecer_meses"
KEY = ["CASEID", "BIDX"]
BASELINE = NUMERIC + CATEGORICAL
HISTORY = ["prior_under_five_deaths", "months_since_first_delivery"]
UPDATED_DEATHS = "prior_under_five_deaths_at_six_months"


def maternal_history(cohort):
    pairs = cohort[KEY + [BIRTH]].merge(cohort[["CASEID", BIRTH, AGE]], on="CASEID",
                                        suffixes=("", "_sibling"))
    # Only siblings born in a strictly earlier month can contribute.
    earlier = pairs.loc[pairs[f"{BIRTH}_sibling"].lt(pairs[BIRTH])].copy()
    death_month = earlier[f"{BIRTH}_sibling"] + earlier[AGE]
    under_five = earlier[AGE].lt(60)
    # Month of death must precede the landmark to avoid within-month ambiguity.
    earlier[HISTORY[0]] = under_five & death_month.lt(earlier[BIRTH])
    earlier[UPDATED_DEATHS] = under_five & death_month.lt(earlier[BIRTH] + 6)
    earlier[HISTORY[1]] = earlier[BIRTH] - earlier[f"{BIRTH}_sibling"]
    features = earlier.groupby(KEY).agg({HISTORY[0]: "sum", HISTORY[1]: "max", UPDATED_DEATHS: "sum"})
    return cohort.join(features, on=KEY).fillna({column: 0 for column in [*HISTORY, UPDATED_DEATHS]})


def vaccination_coverage(eligible):
    counts = {}
    for module, index in [("REC43", "HIDX"), ("REC95", "IDX95")]:
        keys = pd.read_csv(COHORT.parent / f"{module}_2023.csv", usecols=["CASEID", index],
                           dtype={"CASEID": str}).rename(columns={index: "BIDX"})
        keys["CASEID"] = keys["CASEID"].str.strip()
        counts[module] = len(eligible[KEY].merge(keys, on=KEY, validate="one_to_one"))
    return counts


def alert_cutoff(y, scores, false_positive_budget):
    """Largest complete score tier under a validation false-positive budget."""
    negative = np.sort(scores[y == 0])[::-1]
    if false_positive_budget >= len(negative):
        return float(scores.min())
    return float(np.nextafter(np.float64(negative[false_positive_budget]), np.inf))


def compare(data, partitions, columns, candidates):
    y = data[TARGET].to_numpy(dtype=int)
    train, validation, test = (partitions[part] for part in ("train", "validation", "test"))
    preprocessor = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         [column for column in columns if column not in CATEGORICAL]),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    x_train = preprocessor.fit_transform(data.iloc[train])
    x_val = preprocessor.transform(data.iloc[validation])
    x_test = preprocessor.transform(data.iloc[test])
    train_x, train_y = SMOTE(random_state=SEED).fit_resample(x_train, y[train])
    false_positive_budget = int(0.05 * (y[validation] == 0).sum())
    results = {}
    for name, options in candidates.items():
        fitted = [clone(candidate).fit(train_x, train_y) for candidate in options]
        model = max(fitted, key=lambda fitted_model: average_precision_score(
            y[validation], fitted_model.predict_proba(x_val)[:, 1]))
        val_scores = model.predict_proba(x_val)[:, 1]
        test_scores = model.predict_proba(x_test)[:, 1].astype(np.float64)
        threshold = validation_threshold(y[validation], val_scores)
        alert_threshold = alert_cutoff(y[validation], val_scores, false_positive_budget)
        results[name] = {
            "validation_average_precision": average_precision_score(y[validation], val_scores),
            "test_at_validation_f1": evaluate_scores(y[test], test_scores, threshold),
            "test_at_validation_5pct_false_positive_target": evaluate_scores(y[test], test_scores, alert_threshold),
        }
    return results


def main():
    cohort = pd.read_csv(COHORT, dtype={"HHID": str, "CASEID": str}, low_memory=False)
    cohort["CASEID"] = cohort["CASEID"].str.strip()
    enriched = maternal_history(cohort)
    prenatal = pd.read_csv(COHORT.parent / "REC21_2023.csv", usecols=[*KEY, "Q220A"], dtype={"CASEID": str})
    prenatal["CASEID"] = prenatal["CASEID"].str.strip()
    prenatal["gestation_months"] = pd.to_numeric(prenatal["Q220A"], errors="coerce")
    enriched = enriched.join(prenatal.set_index(KEY)["gestation_months"], on=KEY, validate="one_to_one")
    data = enriched.loc[enriched["meses_desde_nacimiento_hasta_encuesta"].ge(60)].reset_index(drop=True)
    original_parts = split_cohort(data)
    gestation = data["gestation_months"].between(1, 9).to_numpy()
    six = (~data[AGE].le(6)).to_numpy()
    sets = {
        "birth_all": (np.ones(len(data), dtype=bool), {"five_inputs": BASELINE, "maternal_history": BASELINE + HISTORY}),
        "birth_gestation_subset": (gestation, {"five_inputs": BASELINE, "with_gestation": BASELINE + ["gestation_months"]}),
        "six_month_survivors": (six, {
            "five_inputs": BASELINE, "maternal_history_at_birth": BASELINE + HISTORY,
            "maternal_history_at_six_months": BASELINE + [UPDATED_DEATHS, HISTORY[1]],
        }),
    }
    models = classical_candidates()
    candidates = {name: models[name] for name in ("XGBoost", "Histogram gradient boosting")}
    summary = {
        "exploratory_reuses_original_test": True,
        "eligible_births_matching_vaccination_modules": vaccination_coverage(data),
        "six_month_survivors_with_new_prior_sibling_death": int(
            (six & data[UPDATED_DEATHS].gt(data[HISTORY[0]])).sum()),
        "comparisons": {},
    }
    for population, (eligible, variants) in sets.items():
        partitions = {name: indices[eligible[indices]] for name, indices in original_parts.items()}
        summary["comparisons"][population] = {
            "counts": {name: {"births": len(indices), "deaths": int(data[TARGET].iloc[indices].sum())}
                       for name, indices in partitions.items()},
            "variants": {},
        }
        for variant, columns in variants.items():
            print(f"{population}: {variant}", flush=True)
            summary["comparisons"][population]["variants"][variant] = compare(data, partitions, columns, candidates)

    (DIRECTORY / "resultados_alternativas_endes2023.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
