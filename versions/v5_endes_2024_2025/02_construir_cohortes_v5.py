"""Construye las cohortes limpias E1, E2 y E3 desde ../../database/.

Genera en datos_procesados/:
  - E1 (U5M 60-179m): e1_train_2024.csv, e1_ext_2025.csv
  - E2 (U5M 60-179m): e2_train_2022_2024.csv, e2_ext_2025.csv
  - E3 (Infantil <12m con 1633 REC41, 12-59m): e3_train_2024.csv, e3_ext_2025.csv

Reglas anti-fuga:
  - Deduplicación estricta por HHID (priorizando encuesta más reciente).
  - Cero HHID compartidos entre entrenamiento y validación externa 2025.
  - Cero variables post-nacimiento en X (no se usa B8 ni vacunas ni antropometría).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB_DIR = ROOT.parent.parent / "database"
OUT_DIR = ROOT / "datos_procesados"
RES_DIR = ROOT / "resultados"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def detect_delimiter(path: Path) -> str:
    with path.open("r", encoding="latin-1", newline="") as f:
        header = f.readline()
    return ";" if header.count(";") > header.count(",") else ","


def to_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = str(val).strip().replace(",", ".")
    if not s or s.upper() in {"NA", "NAN", "NULL", ""}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def to_int(val: str | None) -> int | None:
    f = to_float(val)
    return int(round(f)) if f is not None else None


def normalize_hhid(val: str | None) -> str:
    s = (val or "").strip()
    return s.lstrip("0") or "0" if s.isdigit() else s


def extract_hhid_from_caseid(caseid: str) -> str:
    digits = caseid[:9].strip()
    return digits.lstrip("0") or "0" if digits.isdigit() else digits


def read_dict_csv(path: Path) -> list[dict[str, str]]:
    delim = detect_delimiter(path)
    with path.open("r", encoding="latin-1", newline="") as f:
        reader = csv.DictReader(f, delimiter=delim)
        if reader.fieldnames:
            reader.fieldnames = [c.strip().strip('"').lstrip("\ufeff").lstrip("ï»¿") for c in reader.fieldnames]
        return list(reader)


def load_year_tables(year: int, include_rec41: bool = False) -> tuple[dict, dict, dict, dict]:
    ydir = DB_DIR / f"endes_{year}"

    rec0111 = {}
    for r in read_dict_csv(ydir / f"REC0111_{year}.csv"):
        cid = (r.get("CASEID") or "").strip()
        if cid:
            rec0111[cid] = r

    rech0 = {}
    for r in read_dict_csv(ydir / f"RECH0_{year}.csv"):
        hhid = normalize_hhid(r.get("HHID"))
        if hhid:
            rech0[hhid] = r

    rech23 = {}
    for r in read_dict_csv(ydir / f"RECH23_{year}.csv"):
        hhid = normalize_hhid(r.get("HHID"))
        if hhid:
            rech23[hhid] = r

    rec41 = {}
    if include_rec41:
        for r in read_dict_csv(ydir / f"REC41_{year}.csv"):
            cid = (r.get("CASEID") or "").strip()
            midx = str(to_int(r.get("MIDX")) or "").strip()
            if cid and midx:
                rec41[(cid, midx)] = r

    return rec0111, rech0, rech23, rec41


def build_year_records(year: int, mode: str) -> list[dict]:
    """mode='u5m' (60..179m) o mode='infant_perinatal' (12..59m con REC41)."""
    include_rec41 = mode == "infant_perinatal"
    rec0111_map, rech0_map, rech23_map, rec41_map = load_year_tables(year, include_rec41=include_rec41)
    rec21_rows = read_dict_csv(DB_DIR / f"endes_{year}" / f"REC21_{year}.csv")

    by_mother: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rec21_rows:
        cid = (r.get("CASEID") or "").strip()
        if cid:
            by_mother[cid].append(r)

    records: list[dict] = []
    for cid, births in by_mother.items():
        m_row = rec0111_map.get(cid)
        if not m_row:
            continue
        hhid = extract_hhid_from_caseid(cid)
        h0_row = rech0_map.get(hhid, {})
        h23_row = rech23_map.get(hhid, {})

        v008 = to_int(m_row.get("V008"))
        v011 = to_int(m_row.get("V011"))
        if v008 is None or v011 is None:
            continue

        # Ordenar nacimientos de la madre cronológicamente para calcular hermanos fallecidos previos sin fuga
        parsed_births = []
        for b in births:
            b3 = to_int(b.get("B3"))
            bord = to_int(b.get("BORD"))
            b5 = to_int(b.get("B5"))
            b7 = to_int(b.get("B7"))
            if b3 is None or bord is None or b5 is None:
                continue
            parsed_births.append((bord, b3, b5, b7, b))
        parsed_births.sort(key=lambda x: (x[1], x[0]))

        for idx, (bord, b3, b5, b7, b) in enumerate(parsed_births):
            months_since_birth = v008 - b3
            if mode == "u5m":
                if not (60 <= months_since_birth < 180):
                    continue
                target = 1 if (b5 == 0 and b7 is not None and b7 < 60) else 0
            else:
                if not (12 <= months_since_birth < 60):
                    continue
                target = 1 if (b5 == 0 and b7 is not None and b7 < 12) else 0

            # Conteo de hermanos mayores fallecidos antes de este nacimiento
            prev_dead = 0
            for p_bord, p_b3, p_b5, p_b7, _ in parsed_births[:idx]:
                if p_b3 < b3 and p_b5 == 0 and p_b7 is not None and (p_b3 + p_b7) < b3:
                    prev_dead += 1

            bidx = str(to_int(b.get("BIDX")) or "").strip()
            b0 = to_int(b.get("B0"))
            b4 = to_int(b.get("B4"))
            b11 = to_int(b.get("B11"))
            v005 = to_float(m_row.get("V005"))

            row_out = {
                "encuesta_anio": year,
                "CASEID": cid,
                "BIDX": bidx,
                "HHID": hhid,
                "conglomerado": to_int(m_row.get("V021")),
                "estrato": to_int(m_row.get("V022")),
                "peso_muestral": (v005 / 1_000_000.0) if v005 is not None else 1.0,
                "target": target,
                # Predictores estrictamente al nacer / invariantes (REC21 + REC0111)
                "sexo": b4,
                "parto_multiple": 1 if (b0 is not None and b0 > 0) else 0,
                "orden_nacimiento": bord,
                "es_primer_hijo": 1 if bord == 1 else 0,
                "intervalo_previo_meses": b11 if bord > 1 else 0,
                "edad_materna_al_nacer_meses": b3 - v011,
                "hermanos_fallecidos_previos": prev_dead,
                "lengua_materna": to_int(m_row.get("V131")),
                # Contexto materno y socioeconómico (REC0111)
                "educacion_nivel": to_int(m_row.get("V106")),
                "educacion_anios": to_int(m_row.get("V133")),
                "riqueza_quintil": to_int(m_row.get("V190")),
                "riqueza_indice": to_float(m_row.get("V191")),
                "region": to_int(m_row.get("V023")),
                "area": to_int(m_row.get("V025")),
                "departamento": to_int(m_row.get("V024")),
                # Contexto hogar y vivienda limpio (RECH0 + RECH23)
                "hv014_menores5_hogar": to_int(h0_row.get("HV014")),
                "agua_fuente": to_int(h23_row.get("HV201")),
                "saneamiento_tipo": to_int(h23_row.get("HV205")),
                "tiene_electricidad": to_int(h23_row.get("HV206")),
                "material_piso": to_int(h23_row.get("HV213")),
                "material_pared": to_int(h23_row.get("HV214")),
                "material_techo": to_int(h23_row.get("HV215")),
                "combustible_cocina": to_int(h23_row.get("HV226")),
            }

            if include_rec41:
                p_row = rec41_map.get((cid, bidx), {})
                m19 = to_int(p_row.get("M19"))
                # En ENDES M19: 9996/9998/9999 son códigos de no pesado / no sabe
                peso_nacer_g = m19 if (m19 is not None and 300 <= m19 <= 7000) else None
                m14 = to_int(p_row.get("M14"))
                controles_prenatales = m14 if (m14 is not None and m14 < 90) else None
                m17 = to_int(p_row.get("M17"))
                m15 = to_int(p_row.get("M15"))
                m2a = to_int(p_row.get("M2A"))
                row_out.update(
                    {
                        "prenatal_medico": m2a,
                        "controles_prenatales": controles_prenatales,
                        "lugar_parto": m15,
                        "cesarea": 1 if m17 == 1 else (0 if m17 == 0 else None),
                        "peso_nacer_gramos": peso_nacer_g,
                        "bajo_peso_nacer": 1 if (peso_nacer_g is not None and peso_nacer_g < 2500) else (0 if peso_nacer_g is not None else None),
                    }
                )

            records.append(row_out)

    return records


def deduplicate_by_hhid_priority(records_by_year_desc: list[tuple[int, list[dict]]]) -> list[dict]:
    """Deduplica manteniendo únicamente la encuesta más reciente por cada HHID."""
    seen_hhid: set[str] = set()
    kept: list[dict] = []
    for _year, recs in records_by_year_desc:
        year_hhids: set[str] = set()
        for r in recs:
            h = r["HHID"]
            if h in seen_hhid:
                continue
            kept.append(r)
            year_hhids.add(h)
        seen_hhid.update(year_hhids)
    return kept


def filter_exclude_hhids(records: list[dict], excluded_hhids: set[str]) -> list[dict]:
    return [r for r in records if r["HHID"] not in excluded_hhids]


def write_csv(path: Path, rows: list[dict]) -> dict:
    if not rows:
        return {"rows": 0, "positives": 0, "hhids": 0}
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pos = sum(r["target"] for r in rows)
    hhids = len({r["HHID"] for r in rows})
    return {"rows": len(rows), "positives": pos, "prevalence_pct": round(100.0 * pos / len(rows), 3), "hhids": hhids}


def main() -> None:
    print("Construyendo cohortes U5M (2022, 2023, 2024, 2025)...")
    u5m_2022 = build_year_records(2022, "u5m")
    u5m_2023 = build_year_records(2023, "u5m")
    u5m_2024 = build_year_records(2024, "u5m")
    u5m_2025 = build_year_records(2025, "u5m")

    # E1: 2024 -> 2025
    e1_train = u5m_2024
    e1_hhids = {r["HHID"] for r in e1_train}
    e1_ext = filter_exclude_hhids(u5m_2025, e1_hhids)

    # E2: 2022-2024 (dedup 2024 > 2023 > 2022) -> 2025
    e2_train = deduplicate_by_hhid_priority([(2024, u5m_2024), (2023, u5m_2023), (2022, u5m_2022)])
    e2_hhids = {r["HHID"] for r in e2_train}
    e2_ext = filter_exclude_hhids(u5m_2025, e2_hhids)

    # E3: Perinatal Infantil <12m (12..59m con REC41) 2024 -> 2025
    print("Construyendo cohorte perinatal E3 (2024, 2025)...")
    inf_2024 = build_year_records(2024, "infant_perinatal")
    inf_2025 = build_year_records(2025, "infant_perinatal")
    e3_hhids = {r["HHID"] for r in inf_2024}
    e3_ext = filter_exclude_hhids(inf_2025, e3_hhids)

    summary = {
        "E1_train_2024": write_csv(OUT_DIR / "e1_train_2024.csv", e1_train),
        "E1_ext_2025": write_csv(OUT_DIR / "e1_ext_2025.csv", e1_ext),
        "E2_train_2022_2024": write_csv(OUT_DIR / "e2_train_2022_2024.csv", e2_train),
        "E2_ext_2025": write_csv(OUT_DIR / "e2_ext_2025.csv", e2_ext),
        "E3_train_2024_perinatal": write_csv(OUT_DIR / "e3_train_2024.csv", inf_2024),
        "E3_ext_2025_perinatal": write_csv(OUT_DIR / "e3_ext_2025.csv", e3_ext),
    }

    (RES_DIR / "resumen_cohortes_v5.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
