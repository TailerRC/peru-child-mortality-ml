"""Audita esquemas, llaves, delimitadores y solapamiento de hogares en ENDES 2022-2025.

Lee directamente desde ../../database/endes_<anio>/ y guarda un reporte JSON en
resultados/auditoria_esquemas_v5.json para verificar compatibilidad antes de
construir las cohortes E1, E2 y E3.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB_DIR = ROOT.parent.parent / "database"
OUT_DIR = ROOT / "resultados"
OUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = [2022, 2023, 2024, 2025]
BASE_TABLES = ["REC21", "REC0111", "RECH0", "RECH23"]
PERINATAL_TABLES = ["REC41", "REC94"]

KEY_COLS_CHECK = {
    "REC21": ["CASEID", "BIDX", "BORD", "B0", "B2", "B3", "B4", "B5", "B7", "B8", "B11", "B12"],
    "REC0111": ["CASEID", "V005", "V011", "V012", "V021", "V022", "V023", "V024", "V025", "V106", "V131", "V133", "V190", "V191"],
    "RECH0": ["HHID", "HV005", "HV021", "HV022", "HV023", "HV024", "HV025", "UBIGEO"],
    "RECH23": ["HHID", "HV201", "HV205", "HV206", "HV213", "HV214", "HV215", "HV226"],
    "REC41": ["CASEID", "HIDX", "M2A", "M2B", "M14", "M15", "M17", "M19"],
    "REC94": ["CASEID", "IDX94", "S411D", "S411E", "S426"],
}


def detect_delimiter(path: Path) -> str:
    """Detecta si el CSV usa ',' o ';' en la cabecera."""
    with path.open("r", encoding="latin-1", newline="") as f:
        header = f.readline()
    return ";" if header.count(";") > header.count(",") else ","


def read_header_and_count(path: Path) -> tuple[list[str], int, str]:
    """Devuelve columnas limpias, conteo de filas y delimitador."""
    delim = detect_delimiter(path)
    with path.open("r", encoding="latin-1", newline="") as f:
        reader = csv.reader(f, delimiter=delim)
        header = [c.strip().strip('"') for c in next(reader)]
        n_rows = sum(1 for _ in reader)
    return header, n_rows, delim


def extract_hhids_from_rec21(path: Path) -> tuple[set[str], set[str]]:
    """Extrae HHIDs únicos y conglomerados V021 de REC21 / REC0111."""
    delim = detect_delimiter(path)
    hhids: set[str] = set()
    with path.open("r", encoding="latin-1", newline="") as f:
        reader = csv.DictReader(f, delimiter=delim)
        reader.fieldnames = [c.strip().strip('"') for c in (reader.fieldnames or [])]
        for row in reader:
            cid = (row.get("CASEID") or "").strip()
            if len(cid) >= 9:
                hhids.add(cid[:9].strip())
    return hhids, set()


def extract_v021_from_rec0111(path: Path) -> set[str]:
    """Extrae conglomerados V021 únicos desde REC0111."""
    delim = detect_delimiter(path)
    clusters: set[str] = set()
    with path.open("r", encoding="latin-1", newline="") as f:
        reader = csv.DictReader(f, delimiter=delim)
        reader.fieldnames = [c.strip().strip('"') for c in (reader.fieldnames or [])]
        for row in reader:
            v021 = (row.get("V021") or "").strip()
            if v021:
                clusters.add(v021)
    return clusters


def main() -> None:
    report: dict = {"years": {}, "overlap_hhid": {}, "overlap_v021": {}}
    hhids_by_year: dict[int, set[str]] = {}
    v021_by_year: dict[int, set[str]] = {}

    for year in YEARS:
        year_dir = DB_DIR / f"endes_{year}"
        tables = BASE_TABLES + (PERINATAL_TABLES if year >= 2024 else [])
        year_info: dict = {}
        for tbl in tables:
            csv_path = year_dir / f"{tbl}_{year}.csv"
            if not csv_path.exists():
                year_info[tbl] = {"exists": False}
                continue
            cols, n_rows, delim = read_header_and_count(csv_path)
            col_set = set(cols)
            expected = KEY_COLS_CHECK.get(tbl, [])
            present = [c for c in expected if c in col_set]
            missing = [c for c in expected if c not in col_set]
            year_info[tbl] = {
                "exists": True,
                "rows": n_rows,
                "n_cols": len(cols),
                "delimiter": delim,
                "expected_present": present,
                "expected_missing": missing,
                "sample_cols": cols[:20],
            }
        report["years"][str(year)] = year_info

        rec21_path = year_dir / f"REC21_{year}.csv"
        rec0111_path = year_dir / f"REC0111_{year}.csv"
        if rec21_path.exists():
            hhids, _ = extract_hhids_from_rec21(rec21_path)
            hhids_by_year[year] = hhids
        if rec0111_path.exists():
            v021_by_year[year] = extract_v021_from_rec0111(rec0111_path)

    for i, y1 in enumerate(YEARS):
        for y2 in YEARS[i + 1 :]:
            if y1 in hhids_by_year and y2 in hhids_by_year:
                ov_h = len(hhids_by_year[y1] & hhids_by_year[y2])
                report["overlap_hhid"][f"{y1}_{y2}"] = ov_h
            if y1 in v021_by_year and y2 in v021_by_year:
                ov_v = len(v021_by_year[y1] & v021_by_year[y2])
                report["overlap_v021"][f"{y1}_{y2}"] = ov_v

    out_path = OUT_DIR / "auditoria_esquemas_v5.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== RESUMEN AUDITORÍA ESQUEMAS ENDES 2022-2025 ===")
    for year in YEARS:
        print(f"\n[Año {year}]")
        for tbl, info in report["years"][str(year)].items():
            if not info.get("exists"):
                print(f"  - {tbl}: NO ENCONTRADO")
            else:
                print(
                    f"  - {tbl}: {info['rows']} filas, {info['n_cols']} cols, delim='{info['delimiter']}', "
                    f"faltantes={info['expected_missing']}"
                )
    print("\nSolapamiento HHID entre años:", report["overlap_hhid"])
    print("Solapamiento V021 entre años:", report["overlap_v021"])
    print(f"\nReporte guardado en: {out_path}")


if __name__ == "__main__":
    main()
