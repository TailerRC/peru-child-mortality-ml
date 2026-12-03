"""Construye cohortes modernas (5-15 años antes de la encuesta) de ENDES 2022-2023 y ENDES 2025.

- Ventana elegible: 60 <= BEDAD < 180 (seguimiento completo de 60 meses, evitando el sesgo
  de período y truncamiento por edad materna de los años 80 y 90).
- Desarrollo: ENDES 2023 + ENDES 2022 deduplicado por HHID (priorizando 2023).
- Validación externa temporal: ENDES 2025 excluyendo cualquier HHID presente en 2022-2023.
- Preserva también un indicador de conglomerado (V021) compartido para análisis de sensibilidad.

Uso: python3 Project/reconstruir_cohorte_2022_2025.py
"""

from collections import defaultdict
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Data"
OUT_DEV = DATA / "endes_2022_2023_cohorte_moderna.csv"
OUT_EXT = DATA / "endes_2025_validacion_externa.csv"

MIN_MONTHS = 60
MAX_MONTHS = 180  # 15 años antes de la encuesta (exclusivo: 60..179 meses)

SURVEYS = {
    2022: (DATA / "REC21_2022.csv", DATA / "REC0111_2022.csv"),
    2023: (DATA / "REC21_2023.csv", DATA / "REC0111_2023.csv"),
    2025: (DATA / "ENDES_2025" / "REC21_2025.csv", DATA / "ENDES_2025" / "REC0111_2025.csv"),
}

OUTPUT_FIELDS = [
    "encuesta_anio",
    "CASEID",
    "BIDX",
    "HHID",
    "conglomerado",
    "estrato",
    "peso_muestral",
    "nacimiento_cmc",
    "nacimiento_anio",
    "meses_desde_nacimiento_hasta_encuesta",
    "edad_al_fallecer_meses",
    "desenlace_antes_de_5",
    "conglomerado_compartido_con_dev",
    # Predictores estrictamente al nacer / invariantes
    "predictor_sexo",
    "predictor_parto_multiple",
    "predictor_orden_nacimiento",
    "predictor_es_primer_hijo",
    "predictor_intervalo_previo_meses",
    "predictor_edad_materna_al_nacer_meses",
    "predictor_hermanos_fallecidos_previos",
    "predictor_lengua_materna",
    # Contexto materno, socioeconómico y geográfico (REC0111)
    "contexto_educacion_nivel",
    "contexto_educacion_anios",
    "contexto_riqueza_quintil",
    "contexto_riqueza_indice",
    "contexto_region",
    "contexto_area",
    "contexto_departamento",
]


def open_csv_dict(path: Path):
    fh = path.open("r", encoding="latin1", errors="replace", newline="")
    first = fh.readline()
    delim = ";" if first.count(";") > first.count(",") else ","
    fh.seek(0)
    reader = csv.DictReader(fh, delimiter=delim)
    reader.fieldnames = [c.strip().lstrip("ï»¿").upper() for c in reader.fieldnames]
    return fh, reader


def parse_int(val: str):
    s = (val or "").strip()
    return int(s) if s else None


def parse_float(val: str):
    s = (val or "").strip().replace(",", ".")
    return float(s) if s else None


def load_survey(year: int):
    rec21_path, rec0111_path = SURVEYS[year]

    mothers = {}
    fh_m, r_m = open_csv_dict(rec0111_path)
    with fh_m:
        for row in r_m:
            cid = row["CASEID"].strip()
            if not cid or cid in mothers:
                raise ValueError(f"REC0111 {year}: CASEID vacío o duplicado ({cid!r})")
            v011 = parse_int(row["V011"])
            v005 = parse_int(row["V005"])
            v021 = parse_int(row["V021"])
            v022 = parse_int(row["V022"])
            mothers[cid] = {
                "HHID": cid[:9],
                "V011": v011,
                "V005": v005,
                "V021": v021,
                "V022": v022,
                "V023": parse_int(row["V023"]),
                "V024": parse_int(row["V024"]),
                "V025": parse_int(row["V025"]),
                "V106": parse_int(row["V106"]),
                "V131": parse_int(row["V131"]),
                "V133": parse_int(row["V133"]),
                "V190": parse_int(row["V190"]),
                "V191": parse_float(row["V191"]),
            }

    # Cargar todos los nacimientos de REC21 para calcular historial previo de hermanos sin fuga
    births_by_mother = defaultdict(list)
    seen_keys = set()
    fh_b, r_b = open_csv_dict(rec21_path)
    with fh_b:
        for row in r_b:
            cid = row["CASEID"].strip()
            bidx = parse_int(row["BIDX"])
            key = (cid, bidx)
            if not cid or bidx is None or key in seen_keys:
                raise ValueError(f"REC21 {year}: clave vacía o duplicada {key}")
            seen_keys.add(key)
            if cid not in mothers:
                raise ValueError(f"REC21 {year}: CASEID sin madre en REC0111 ({cid})")

            b0 = parse_int(row["B0"])
            b3 = parse_int(row["B3"])
            b4 = parse_int(row["B4"])
            b5 = parse_int(row["B5"])
            b7 = parse_int(row["B7"])
            b11 = parse_int(row["B11"])
            bord = parse_int(row["BORD"])
            bcmc = parse_int(row["BCMC"])
            bedad = parse_int(row["BEDAD"])

            if b5 not in (0, 1) or bedad is None or bedad < 0 or b3 is None or bcmc is None:
                raise ValueError(f"REC21 {year}: datos básicos inválidos en {key}")
            if bedad != (bcmc - b3):
                raise ValueError(f"REC21 {year}: BEDAD != BCMC - B3 en {key}")
            if b5 == 1 and b7 is not None:
                raise ValueError(f"REC21 {year}: vivo con B7 en {key}")
            if b5 == 0 and (b7 is None or b7 < 0 or b7 > bedad):
                raise ValueError(f"REC21 {year}: fallecido con B7 inválido en {key}")

            births_by_mother[cid].append({
                "BIDX": bidx,
                "BORD": bord,
                "B0": b0,
                "B3": b3,
                "B4": b4,
                "B5": b5,
                "B7": b7,
                "B11": b11,
                "BEDAD": bedad,
            })

    records = []
    all_hhids = set()
    all_clusters = set()
    for cid, m in mothers.items():
        all_hhids.add(m["HHID"])
        all_clusters.add(m["V021"])

    for cid, blist in births_by_mother.items():
        m = mothers[cid]
        if None in (m["V011"], m["V005"], m["V021"], m["V022"]):
            raise ValueError(f"REC0111 {year}: faltan metadatos clave en madre con nacimientos ({cid})")
        for b in blist:
            bedad = b["BEDAD"]
            if not (MIN_MONTHS <= bedad < MAX_MONTHS):
                continue

            # Hermanos nacidos estrictamente antes que fallecieron <60m antes del nacimiento índice
            prior_u5_deaths = 0
            for sib in blist:
                if sib["B3"] < b["B3"] and sib["B5"] == 0 and sib["B7"] < 60:
                    if (sib["B3"] + sib["B7"]) < b["B3"]:
                        prior_u5_deaths += 1

            death_u5 = 1 if (b["B5"] == 0 and b["B7"] < 60) else 0
            es_primer_hijo = 1 if (b["BORD"] == 1 or b["B11"] is None) else 0
            birth_year = 1900 + (b["B3"] - 1) // 12

            records.append({
                "encuesta_anio": year,
                "CASEID": cid,
                "BIDX": b["BIDX"],
                "HHID": m["HHID"],
                "conglomerado": m["V021"],
                "estrato": m["V022"],
                "peso_muestral": round(m["V005"] / 1_000_000, 6),
                "nacimiento_cmc": b["B3"],
                "nacimiento_anio": birth_year,
                "meses_desde_nacimiento_hasta_encuesta": bedad,
                "edad_al_fallecer_meses": "" if b["B7"] is None else b["B7"],
                "desenlace_antes_de_5": death_u5,
                "conglomerado_compartido_con_dev": 0,
                "predictor_sexo": "masculino" if b["B4"] == 1 else "femenino",
                "predictor_parto_multiple": 1 if b["B0"] > 0 else 0,
                "predictor_orden_nacimiento": b["BORD"],
                "predictor_es_primer_hijo": es_primer_hijo,
                "predictor_intervalo_previo_meses": "" if b["B11"] is None else b["B11"],
                "predictor_edad_materna_al_nacer_meses": b["B3"] - m["V011"],
                "predictor_hermanos_fallecidos_previos": prior_u5_deaths,
                "predictor_lengua_materna": "" if m["V131"] is None else m["V131"],
                "contexto_educacion_nivel": "" if m["V106"] is None else m["V106"],
                "contexto_educacion_anios": "" if m["V133"] is None else m["V133"],
                "contexto_riqueza_quintil": "" if m["V190"] is None else m["V190"],
                "contexto_riqueza_indice": "" if m["V191"] is None else f"{m['V191']:.6f}",
                "contexto_region": "" if m["V024"] is None else m["V024"],
                "contexto_area": "" if m["V025"] is None else m["V025"],
                "contexto_departamento": "" if m["V023"] is None else m["V023"],
            })

    return records, all_hhids, all_clusters


def write_csv(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=OUTPUT_FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    r23, hh23_all, cl23_all = load_survey(2023)
    r22, hh22_all, cl22_all = load_survey(2022)
    r25, _, _ = load_survey(2025)

    # Deduplicar 2022 contra TODOS los HHID presentes en 2023
    r22_dedup = [row for row in r22 if row["HHID"] not in hh23_all]
    dev_rows = r23 + r22_dedup
    dev_hhids = hh23_all | hh22_all
    dev_clusters = cl23_all | cl22_all

    # Validación externa 2025: excluir cualquier HHID presente en 2022 o 2023
    ext_rows = []
    excluded_ext_hh = 0
    for row in r25:
        if row["HHID"] in dev_hhids:
            excluded_ext_hh += 1
            continue
        row["conglomerado_compartido_con_dev"] = 1 if row["conglomerado"] in dev_clusters else 0
        ext_rows.append(row)

    # Comprobaciones estrictas de cero solapamiento de hogares
    dev_hh_used = {r["HHID"] for r in dev_rows}
    ext_hh_used = {r["HHID"] for r in ext_rows}
    assert len(dev_hh_used & ext_hh_used) == 0, "Solapamiento de HHID entre desarrollo y 2025"

    write_csv(OUT_DEV, dev_rows)
    write_csv(OUT_EXT, ext_rows)

    dev_deaths = sum(r["desenlace_antes_de_5"] for r in dev_rows)
    ext_deaths = sum(r["desenlace_antes_de_5"] for r in ext_rows)
    ext_strict_cl = [r for r in ext_rows if r["conglomerado_compartido_con_dev"] == 0]
    ext_strict_deaths = sum(r["desenlace_antes_de_5"] for r in ext_strict_cl)

    print(f"Desarrollo 2022+2023 -> {OUT_DEV}")
    print(f"  Nacimientos: {len(dev_rows):,} (2023: {len(r23):,}, 2022 deduplicado: {len(r22_dedup):,}, excluidos de 2022: {len(r22) - len(r22_dedup):,})")
    print(f"  Hogares únicos: {len(dev_hh_used):,} | Fallecidos <5: {dev_deaths:,} ({100*dev_deaths/len(dev_rows):.2f}%)")
    print(f"  Años de nacimiento: {min(r['nacimiento_anio'] for r in dev_rows)}–{max(r['nacimiento_anio'] for r in dev_rows)}")
    print(f"Validación externa 2025 -> {OUT_EXT}")
    print(f"  Nacimientos: {len(ext_rows):,} (excluidos por HHID compartido: {excluded_ext_hh:,})")
    print(f"  Hogares únicos: {len(ext_hh_used):,} | Fallecidos <5: {ext_deaths:,} ({100*ext_deaths/len(ext_rows):.2f}%)")
    print(f"  Subconjunto sin conglomerado compartido: {len(ext_strict_cl):,} nacimientos, {ext_strict_deaths:,} fallecidos ({100*ext_strict_deaths/len(ext_strict_cl):.2f}%)")
    print(f"  Años de nacimiento: {min(r['nacimiento_anio'] for r in ext_rows)}–{max(r['nacimiento_anio'] for r in ext_rows)}")


if __name__ == "__main__":
    main()
