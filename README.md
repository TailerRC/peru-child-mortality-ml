# Predicción de Mortalidad en Menores de 5 Años en Perú (ENDES 2022–2025 · ICMHI 2027)

Repositorio con las **4 versiones evolutivas** del proyecto, la **auditoría metodológica completa** y el borrador actualizado del abstract para **ICMHI 2027**.

---

## Estructura del repositorio

```text
├── README.md                                 # Documentación general del proyecto
├── audits/
│   ├── comparativa_4_versiones.md            # Tabla comparativa detallada V1–V4
│   └── Evidencia_XGBoost_ENDES_2023.html     # Evidencia reproducible de fuga en V1
├── versions/
│   ├── v1_original/                          # Notebook, propuesta y reporte original (sin modificar)
│   ├── v2_primera_auditoria_2023/            # 1.ª corrección sin fuga (solo ENDES 2023, 1987–2018)
│   ├── v3_cohorte_moderna_ext2025/           # Cohorte moderna 2022–2023 + validación externa ENDES 2025
│   └── v4_icmhi2027_final/                   # Mejora sobre V3: IC 95 %, p-valores, calibración, SHAP y abstract final
└── Project/                                  # Espacio de trabajo con diccionarios PDF y scripts ejecutables
```

---

## Comparativa de las 4 versiones

La **Versión 4** nace directamente sobre los mismos datos, particiones y modelos entrenados de la **Versión 3** (no reentrena ni cambia el diseño); le añade encima inferencia estadística (IC 95 % y p-valores), calibración por deciles, explicabilidad SHAP y el análisis de sensibilidad 2019–2021.

| Dimensión | V1 · Original | V2 · 1.ª corrección | V3 · Cohorte moderna + Ext 2025 | V4 · Mejora sobre V3 *(final)* |
| --- | --- | --- | --- | --- |
| **Carpeta** | `versions/v1_original/` | `versions/v2_primera_auditoria_2023/` | `versions/v3_cohorte_moderna_ext2025/` | `versions/v4_icmhi2027_final/` |
| **Encuestas y muestra** | ENDES 2023 mal filtrada: 24 260 registros (vivos 12–35 **años**; 468 fallecidos `>12m`). | ENDES 2023 corregida (`≥60m`): 42 753 nacimientos, 1 269 muertes `<5` (**1987–2018**). | **ENDES 2022+2023** deduplicada por `HHID` (`60–179m`): **48 242** nac. (1 093 muertes, **2007–2018**) + **ENDES 2025 externa**: **21 107** nac. (394 muertes, **2010–2021**). | **Igual que V3** + sensibilidad en subcohorte estrictamente posterior **2019–2021** (3 366 nac., 75 muertes). |
| **Fugas / solapamiento** | Graves (`child_age_months`, 74,4 % hogares compartidos, vacunas por `BORD`, `PR-AUC` invertido). | Fuga principal resuelta (`0` hogares compartidos), pero con sesgo histórico 1987–2018. | **Cero fugas:** `0` hogares compartidos en desarrollo y entre 2022–2023 y 2025; verificado sin conglomerados `V021` compartidos. | **Igual que V3**. |
| **Predictores y pipeline** | ~47 columnas (varias en `NaN`) + `SMOTE`. | 5 predictores al nacer; mediana en `B11` (44,5 % primogénitos) + `SMOTE` + doble ponderación en MLP/CNN1D (umbrales `0,989`). | **8 predictores al nacer/invariantes** (con indicador de primogénito, hermanos fallecidos previos y lengua materna) vs. **15 (+ contexto `REC0111`)**. **Sin SMOTE** ni doble ponderación. | **Igual que V3** + **SHAP y permutación** (edad materna, intervalo, orden y parto múltiple dominan). |
| **Resultados clave** | Falso `XGBoost` PR-AUC `0,998` / F1 `0,88` (fuga). | `CNN1D` ganó validación (`0,103`) y cayó en prueba (`0,077`, AUC `0,651`, solo interno). | En **ENDES 2025**: `XGBoost` AUC `0,612` (**0,662** ponderado), AP `0,040`, **22,6 %** muertes en top 10 %; `HGBM` AUC `0,621` (**0,674** ponderado); `CNN1D` peor (`0,571`). | **Mismos scores de V3** + **IC 95 %** (`B = 1 000` por hogar), **p-valores** (`HGBM p=0,002`, `XGBoost p=0,006` vs. `CNN1D`) y **calibración** (`HGBM` pendiente `0,981`; `4,64 %` obs vs. `4,71 %` pred en decil 10). |
| **Estado** | Referencia histórica (no válida). | Respaldo intermedio. | Base experimental limpia. | **Lista para envío a ICMHI 2027** (`Abstract_ICMHI_2027_ENDES_2022_2025.docx`). |

---

## Auditoría completa: los 11 errores detectados

### A. Errores en la Versión 1 (`versions/v1_original/`)

1. **Confusión entre años y meses (`B8` vs. `B7`):** `B8` está en **años cumplidos**, no en meses. El filtro `12 <= B8 <= 60` seleccionó vivos de 12 a 35 años, mientras `B7 > 12` excluyó ~80 % de las muertes `< 5` (0–12 meses) e incluyó 227 muertes ocurridas desde los 60 meses.
2. **Fuga directa en `child_age_months`:** se combinó `B8` (12–35 en vivos) con `B7` (13–370 en fallecidos) dentro de `X`. Cualquier valor `> 35` revelaba con 100 % de certeza la clase fallecido. Al retirarla, `XGBoost` pasó de detectar 75/94 fallecimientos a 2/94 (ver [`audits/Evidencia_XGBoost_ENDES_2023.html`](audits/Evidencia_XGBoost_ENDES_2023.html)).
3. **Métrica principal invertida (`PR-AUC = 0,9983`):** `child_alive` se codificó como `yes = 1` (vivos, 98 %), por lo que `average_precision_score` medía supervivencia y no mortalidad.
4. **Partición sin agrupar por hogar (`HHID`):** 74,4 % de la prueba (3 612 de 4 852 filas) compartía hogar/madre con entrenamiento.
5. **Cruce erróneo de vacunas (`REC43` y `REC95`):** se usó `BORD` contra `HIDX`/`IDX95` en vez de `BIDX` (6 345 de 6 347 coincidencias apuntaban a otro hermano).
6. **Variables del hogar perdidas y módulos perinatales ausentes:** el recode `{0: 'no', 1: 'yes'}` convirtió `has_electricity`, `has_radio` y `has_vehicle` en `NaN`, y nunca se cargaron `REC94` ni `REC41`.

### B. Limitaciones y errores en la Versión 2 (`versions/v2_primera_auditoria_2023/`)

7. **Sesgo de período y truncamiento por edad materna (1987–2018):** exigir `meses >= 60` sin acotar año mezcló 31 años de nacimientos. Como ENDES entrevista a mujeres de 15–49 años, los nacimientos de los años 90 provienen casi solo de madres adolescentes cuando la mortalidad histórica era mucho mayor:

   | Período de nacimiento | Nacimientos | Fallecidos `< 5` | Mortalidad `< 5` | Edad materna promedio al nacer |
   | --- | ---: | ---: | ---: | ---: |
   | 1985–1989 | 48 | 3 | 6,25 % | 14,9 años |
   | 1990–1994 | 1 137 | 89 | 7,83 % | 17,8 años |
   | 1995–1999 | 3 825 | 193 | 5,05 % | 20,2 años |
   | 2000–2004 | 6 588 | 247 | 3,75 % | 22,0 años |
   | 2005–2009 | 9 775 | 272 | 2,78 % | 23,7 años |
   | 2010–2014 | 12 213 | 254 | 2,08 % | 25,2 años |
   | 2015–2019 | 9 167 | 211 | 2,30 % | 26,5 años |

8. **Doble corrección de desbalance en redes neuronales (`MLP` y `CNN1D`):** combinar `WeightedRandomSampler` (lotes 50/50) con `CrossEntropyLoss(weight=[1, ~33])` saturó las probabilidades hacia `1,0` (umbrales de `0,9887` y `0,9889`).
9. **Imputación ciega de primogénitos en `B11` + `SMOTE`:** 19 043 de 42 753 nacimientos (44,5 %) son primeros hijos sin intervalo previo; imputar mediana sin indicador explícito y aplicar `SMOTE` interpoló combinaciones artificiales.
10. **Sobreajuste de `CNN1D` y falta de validación externa temporal:** `CNN1D` sobre 6 columnas tabulares ganó validación (`0,103`) y cayó en prueba (`0,077`), sin validación en otro año ni ponderación muestral.
11. **Solapamiento de hogares entre encuestas:** al ampliar a 2022–2025 se detectaron **1 155 `HHID`** compartidos entre ENDES 2022 y 2023 y **579 `HHID`** entre ENDES 2023 y 2025 (0 entre 2022 y 2025), deduplicados estrictamente en V3.

---

## Resultados finales (V3 + V4 en validación externa ENDES 2025)

Evaluación sobre **ENDES 2025** (21 107 nacimientos, 394 muertes `< 5`, prevalencia 1,87 %, 14 122 hogares únicos, 0 hogares compartidos con 2022–2023) usando los **8 predictores estrictamente al nacer / invariantes**:

| Modelo | Val AP (22–23) | Ext 2025 AP (IC 95 %) | Ext 2025 ROC-AUC (IC 95 %) | Ext 2025 wROC-AUC (`V005`) | Top 10 % riesgo: Sens. / Prec. | p vs. `CNN1D` |
| --- | ---: | --- | --- | --- | --- | ---: |
| **XGBoost** *(elegido en val)* | **0,081** | 0,040 (0,030–0,056) | 0,612 (0,582–0,645) | 0,662 (0,601–0,723) | **22,6 %** (89/394) / 4,6 % | **0,006** |
| **HistGradientBoosting** | 0,072 | 0,039 (0,030–0,055) | **0,621** (0,591–0,651) | **0,674** (0,613–0,730) | **23,6 %** (93/394) / 4,8 % | **0,002** |
| **Logistic regression** | 0,069 | **0,044** (0,031–0,062) | 0,600 (0,566–0,632) | 0,645 (0,558–0,718) | 21,3 % (84/394) / 4,6 % | **0,040** |
| **Random forest** | 0,067 | 0,039 (0,030–0,056) | 0,610 (0,580–0,640) | 0,657 (0,599–0,711) | 21,6 % (85/394) / 4,5 % | **0,006** |
| **MLP** | 0,068 | 0,040 (0,029–0,060) | 0,588 (0,554–0,620) | 0,642 (0,552–0,717) | 19,0 % (75/394) / 4,2 % | 0,266 |
| **CNN1D** | 0,070 | 0,033 (0,025–0,047) | 0,571 (0,540–0,601) | 0,566 (0,497–0,638) | 16,0 % (63/394) / 3,6 % | ref. |

- **Sin conglomerados (`V021`) compartidos (14 749 nac., 275 muertes):** `HistGradientBoosting` AUC `0,634`, `XGBoost` `0,631`.
- **Calibración en ENDES 2025:** `HistGradientBoosting` obtuvo pendiente logística `0,981` (decil 10: `4,64 %` observado vs. `4,71 %` predicho, casi 5× el decil 1 con `0,95 %`).
- **Explicabilidad (`XGBoost`, caída de ROC-AUC al permutar):** edad materna al nacer (`0,040`), intervalo previo (`0,031`), orden de nacimiento (`0,030`) y parto múltiple (`0,021`).
- **Contexto socioeconómico (`REC0111`, 15 variables):** mejoró el test interno 2022–2023 (`XGBoost` `0,583 → 0,646`), pero no la validación externa 2025 (`0,614`).
- **Subcohorte estrictamente posterior 2019–2021 (3 366 nac., 75 muertes, período pandémico):** AUC `0,531` en `XGBoost` (`0,614` ponderado) y `0,528` en `HistGradientBoosting` (`0,634` ponderado), reforzando la necesidad de integrar variables perinatales en trabajos futuros.

---

## Reproducibilidad

Los archivos crudos de ENDES (INEI Perú: 2022, 2023 y 2025) y los comprimidos pesados se excluyen con `.gitignore`. Para reproducir V3 y V4 localmente:

1. Colocar los CSV oficiales del INEI en `Project/Data/`:
   - `REC21_2022.csv`, `REC0111_2022.csv`
   - `REC21_2023.csv`, `REC0111_2023.csv`
   - `ENDES_2025/REC21_2025.csv`, `ENDES_2025/REC0111_2025.csv`
2. Ejecutar desde la raíz del repositorio (con `numpy`, `pandas`, `scikit-learn`, `xgboost` y `torch`):

```sh
python3 Project/reconstruir_cohorte_2022_2025.py
python3 Project/evaluar_endes_2022_2025.py Project/resultados_endes_2022_2025.json
python3 Project/analisis_complementario_icmhi_2027.py
```

---

## Pendiente antes del envío a ICMHI 2027

Completar en [`versions/v4_icmhi2027_final/Abstract_ICMHI_2027_ENDES_2022_2025.docx`](versions/v4_icmhi2027_final/Abstract_ICMHI_2027_ENDES_2022_2025.docx): nombres y orden de autores, afiliaciones, correo de correspondencia, biografía del presentador y foto formal.
