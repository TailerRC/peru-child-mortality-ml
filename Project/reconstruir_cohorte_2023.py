"""Reconstruye la cohorte ENDES 2023 para mortalidad antes de 60 meses.

Ejecutar con Python y pandas: python reconstruir_cohorte_2023.py
Las columnas predictor_* son candidatos conocidos al nacer. Las columnas
encuesta_* preservan datos contextuales para revisión, incluidos datos
recogidos después del nacimiento. outcome_*, tiempos e identificadores
sirven para construir y evaluar el desenlace.
"""

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


DATA = Path(__file__).resolve().parent / "Data"
OUTPUT = DATA / "endes2023_cohorte_corregida.csv"
HORIZON_MONTHS = 60
CHILD_KEY = ["CASEID", "BIDX"]


def read_module(module, columns, keys):
    frame = pd.read_csv(DATA / f"{module}_2023.csv", usecols=columns, dtype="string")
    for column in frame:
        frame[column] = frame[column].str.strip().replace("", pd.NA)
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"{module}: claves vacías o duplicadas en {keys}")
    return frame


def attach_module(cohort, module, key_columns, fields, *, require_all=False):
    source_keys = list(key_columns)
    cohort_keys = list(key_columns.values())
    table = read_module(module, source_keys + fields, source_keys).rename(
        columns=key_columns | {column: f"encuesta_{column}" for column in fields}
    )
    matched = table.assign(_matched=True)
    validate = "one_to_one" if cohort_keys == CHILD_KEY else "many_to_one"
    result = cohort.merge(matched, on=cohort_keys, how="left", validate=validate)
    count = int(result.pop("_matched").notna().sum())
    if require_all and count != len(cohort):
        raise ValueError(f"{module}: faltan coincidencias para {len(cohort) - count} nacimientos")
    print(f"{module}: {count:,} nacimientos con coincidencia")
    return result


def build_cohort():
    births = read_module(
        "REC21", CHILD_KEY + ["BORD", "B0", "B3", "B4", "B5", "B7", "B11", "BCMC", "BEDAD"],
        CHILD_KEY,
    )
    maternal_fields = [
        "V012", "V106", "V190", "V191", "V023", "V104", "V131",
        "QD333_1", "QD333_2", "QD333_3", "QD333_4", "QD333_5", "QD333_6",
    ]
    mothers = read_module(
        "REC0111", ["CASEID", "V011", "V005", "V021", "V022", *maternal_fields], ["CASEID"]
    ).rename(columns={column: f"encuesta_{column}" for column in maternal_fields})
    source = births.merge(mothers, on="CASEID", how="left", validate="many_to_one")
    source["HHID"] = source["CASEID"].str.extract(r"^(\d{9})", expand=False)

    values = source[
        ["BIDX", "BORD", "B0", "B3", "B4", "B5", "B7", "B11", "BCMC", "BEDAD",
         "V011", "V005", "V021", "V022"]
    ].apply(pd.to_numeric, errors="raise").astype("Int64")
    age = values["BEDAD"]
    age_at_death = values["B7"]
    alive = values["B5"].eq(1)
    dead = values["B5"].eq(0)
    contradictory = (
        source["HHID"].isna()
        | ~values["B5"].isin([0, 1])
        | age.isna()
        | age.lt(0).fillna(False)
        | age.ne(values["BCMC"] - values["B3"]).fillna(True)
        | (alive & age_at_death.notna())
        | (dead & (age_at_death.isna() | age_at_death.lt(0) | age_at_death.gt(age)))
        | values[["V011", "V005", "V021", "V022"]].isna().any(axis=1)
    )
    if contradictory.any():
        raise ValueError(f"{int(contradictory.sum())} nacimientos con fechas o datos inconsistentes")

    death_before_5 = dead & age_at_death.lt(HORIZON_MONTHS).fillna(False)
    reached_5 = age.ge(HORIZON_MONTHS) & ~death_before_5
    outcome = pd.Series(pd.NA, index=source.index, dtype="Int64")
    outcome.loc[death_before_5] = 1
    outcome.loc[reached_5] = 0
    status = outcome.map({1: "fallecio_antes_de_5", 0: "llego_a_5"}).fillna(
        "seguimiento_incompleto"
    )
    followup = age.clip(upper=HORIZON_MONTHS).where(~death_before_5, age_at_death)
    cohort = pd.DataFrame({
        "CASEID": source["CASEID"],
        "BIDX": source["BIDX"],
        "HHID": source["HHID"],
        "conglomerado": values["V021"],
        "estrato": values["V022"],
        "peso_muestral": values["V005"] / 1_000_000,
        "nacimiento_cmc": values["B3"],
        "meses_desde_nacimiento_hasta_encuesta": age,
        "edad_al_fallecer_meses": age_at_death,
        "seguimiento_meses": followup,
        "evento_observado_antes_de_5": death_before_5.astype("Int64"),
        "desenlace_antes_de_5": outcome,
        "estado_seguimiento": status,
        "predictor_sexo": values["B4"].map({1: "masculino", 2: "femenino"}),
        "predictor_parto_multiple": values["B0"].gt(0).astype("Int64"),
        "predictor_orden_nacimiento": values["BORD"],
        "predictor_intervalo_previo_meses": values["B11"],
        "predictor_edad_materna_al_nacer_meses": values["B3"] - values["V011"],
    }).join(source[[f"encuesta_{column}" for column in maternal_fields]])

    cohort = attach_module(cohort, "REC43", {"CASEID": "CASEID", "HIDX": "BIDX"},
                           [f"H{i}" for i in range(2, 10)])
    cohort = attach_module(cohort, "REC95", {"CASEID": "CASEID", "IDX95": "BIDX"},
                           ["S45B0", "S45D4", "S45P4"])
    cohort = attach_module(cohort, "RECH0", {"HHID": "HHID"},
                           ["HV014", "HV023", "HV024", "HV025", "UBIGEO"], require_all=True)
    return attach_module(
        cohort, "RECH23", {"HHID": "HHID"},
        ["HV205", "HV206", "HV207", "HV212", "HV213", "HV214", "HV215",
         "HV216", "HV238", "SH71", "SH72"], require_all=True,
    )


def main():
    cohort = build_cohort()
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=DATA, delete=False) as file:
        temporary = Path(file.name)
    try:
        cohort.to_csv(temporary, index=False)
        temporary.replace(OUTPUT)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Total: {len(cohort):,}")
    print(cohort["estado_seguimiento"].value_counts().to_string())
    print(OUTPUT)


if __name__ == "__main__":
    main()
