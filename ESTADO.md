# Estado del proyecto

Fecha inicial: 27 de diciembre de 2026.
Última actualización: 27 de diciembre de 2026.

## Estado vigente (listo para entrega e informe)

- **Modelo activo en aplicación, GitHub (`15f65cd`) y Render:** **`v3.0.0-dl`** (`mlp_128_64_32_sin_cw`, 8 variables comunes, umbral `0.15`, inferencia ligera `.npz` sin TensorFlow). Cuenta con evaluación exploratoria sobre INEC Ecuador 2024 (`n = 211,138`) y 2025 (`n = 203,918`).
- **Demostración clínica internacional separada (`CDC-B`):** MLP de 16 variables entrenada con CDC EE. UU. 2022 y evaluada en CDC 2023 sept–dic (`Accuracy = 86.57 %`, `Recall = 35.46 %`, `ROC-AUC = 0.7053`, `PR-AUC = 0.3387`), integrada en la 4.ª pestaña de `app.py` con casos **100 % sintéticos** y sin validación clínica en Ecuador.
- **Experimentos comparativos documentados aparte:** `A_ec_23_24_controlado` (`artifacts/ecuador_a_ec_23_24/`), `ENDI R2` (`artifacts/endi_r2_experimento/`) y `CDC Multi-Año` (`artifacts/cdc_multiyear/`).

---

## Historial de desarrollo y experimentos

- [x] Propuesta y revisión científica incorporadas; estudio de referencia tabular **Wong et al. (2022)** (`doi:10.1038/s41598-022-23782-w`), verificando en su sección *Model development* (`PMC9646808`) que la MLP original no usó `class_weight`.
- [x] Fuentes oficiales verificadas y descargadas: SINASC Brasil 2024 (`2,389,325` filas), CDC EE. UU. 2024 (`3,638,436` filas) e INEC Ecuador ENV 2024 (`217,986` filas, Banco de Datos Abiertos CC BY 4.0).
- [x] Variables homologadas y horizonte definido (`evidence/manifiesto_fuentes.csv`, `evidence/matriz_variables.csv`), documentando salvedades de `hij_viv - p_emb` en INEC ante partos múltiples con mortinato (`14/966` primigestas dobles).
- [x] Particiones temporales estrictas por mes de nacimiento (`mes 1-8` train, `mes 9` calibración, `mes 10` selección/umbral, `mes 11-12` test) sobre muestra balanceada de `500,000` registros (`250,000` por país).
- [x] Modelo Deep Learning `mlp_128_64_32_sin_cw` (`v3.0.0-dl`) entrenado con ingeniería de características basales sin fuga (`ObstetricFeatureEngineer` en `src/schema.py`), seleccionado en mes 10, exportado en `.keras` y `.npz` (`diff = 1.49e-08`), conservando `resultados_v1_hgb.json` y `resultados_v2_dl.json` para trazabilidad.
- [x] Notebook actualizado ejecutado (`notebooks/entrenamiento_parto_prematuro.ipynb`) con salidas reales y código sin comentarios.
- [x] Aplicación actualizada (`app.py`, `src/inference.py`) con métricas de lote calculadas con probabilidades sin redondear, validación estricta de CSV y gráficas Base64 inline.

## Resultados reales v3.0.0-dl (ejecución `20261227T173240Z`, `mlp_128_64_32_sin_cw`, umbral `0.15`)

- **Comparación en validación (mes 10, `n=41,807`):**
  - `logistic_regression_ref`: ROC-AUC `0.6393`, PR-AUC `0.2620`, F1 `0.2733`, Brier `0.0878`.
  - `hist_gradient_boosting_ref`: ROC-AUC `0.6423`, PR-AUC `0.2701`, F1 `0.2737`, Brier `0.0876`.
  - `mlp_128_64_32_sin_cw` (seleccionada): ROC-AUC `0.6423`, PR-AUC `0.2689`, F1 `0.2722`, Brier `0.0878`.
  - `mlp_128_64_32_cw_calibrada` (`class_weight` + Platt scaling en mes 9): ROC-AUC `0.6428`, PR-AUC `0.2681`, F1 `0.2735`, Brier `0.0875` (sin calibrar: `0.2179`).
- **Desempeño del modelo congelado (`umbral = 0.15`):**
  - Entrenamiento (`n=337,027`): Accuracy `0.8447`, Recall `0.2462`, Especificidad `0.9238`, Precision `0.2996`, F1 `0.2703`, ROC-AUC `0.6357`, PR-AUC `0.2716`, Brier `0.0951` (ref `0.1032`), ECE `0.0039`.
  - Validación calibración mes 9 (`n=41,496`): Accuracy `0.8539`, Recall `0.2504`, Especificidad `0.9254`, Precision `0.2846`, F1 `0.2664`, ROC-AUC `0.6361`, PR-AUC `0.2585`, Brier `0.0875` (ref `0.0947`), ECE `0.0121`.
  - Validación selección mes 10 (`n=41,807`): Accuracy `0.8542`, Recall `0.2534`, Especificidad `0.9267`, Precision `0.2941`, F1 `0.2722`, ROC-AUC `0.6423`, PR-AUC `0.2689`, Brier `0.0878` (ref `0.0960`), ECE `0.0128`.
  - Prueba interna meses 11–12 (`n=79,670`): Accuracy `0.8520`, Recall `0.2469`, Especificidad `0.9263`, Precision `0.2911`, F1 `0.2672`, ROC-AUC `0.6346`, PR-AUC `0.2634`, Brier `0.0895` (ref `0.0973`), ECE `0.0105`, Matriz `[[65732, 5233], [6556, 2149]]` (`6,556` falsos negativos).
  - Prueba Brasil (`n=38,456`): Accuracy `0.8370`, Recall `0.2265`, ROC-AUC `0.6005`, PR-AUC `0.2348`, Brier `0.0943`.
  - Prueba EE. UU. (`n=41,214`): Accuracy `0.8660`, Recall `0.2671`, ROC-AUC `0.6624`, PR-AUC `0.2926`, Brier `0.0850`.
  - Reevaluación exploratoria Ecuador INEC ENV 2024 (`n=211,138`, prevalencia `7.83%`): Accuracy `0.8468`, Recall `0.2437`, Especificidad `0.8980`, Precision `0.1688`, F1 `0.1994`, ROC-AUC `0.6015`, PR-AUC `0.1943`, Brier `0.0688` (ref `0.0722`), ECE `0.0390`, Matriz `[[174759, 19845], [12505, 4029]]` (`12,505` falsos negativos).

## Despliegue

- **Repositorio GitHub:** `https://github.com/AlejoZ2000/proyecto-parto-prematuro` (actualmente publicado en `v2.0.0-dl`, `commit 773280f`).
- **Servicio Render:** `https://parto-prematuro-prototipo.onrender.com` (plan Free, actualmente corriendo `v2.0.0-dl`).
- **Cambios `v3.0.0-dl`:** Publicados en GitHub (`commit 107c6e9`) y desplegados en Render.

## Análisis de viabilidad de LSTM (27 de diciembre de 2026)

- **Conclusión técnica:** **No es viable ni metodológicamente válido** incorporar una LSTM real sobre los datos actuales del proyecto (SINASC Brasil 2024, CDC EE. UU. 2024 e INEC Ecuador 2024), porque los tres son **registros vitales transversales al nacimiento** (1 fila por nacido vivo), sin identificador de madre/embarazo ni secuencias longitudinales de consultas prenatales o señales fisiológicas.
- **Evidencia de literatura (`Grupo1`):** Los estudios con LSTM/RNN exitosos usan historias clínicas electrónicas longitudinales privadas (`Zhang et al. 2022` AUC 0.651; `AlSaad et al. 2022` ROC-AUC 0.78–0.82; `Qian et al. 2025` AUC 0.851, todos con datos hospitalarios no públicos), señales EHG (`Goldsztejn & Nehorai 2023` AUC 0.78 en TPEHG/TPEHGT de PhysioNet, n=159; `Ben Ghorbal et al. 2025` n=58), o microbioma longitudinal (`Sharma & Xu 2021`). Ninguno es compatible con la población ni las variables de INEC Ecuador 2024.
- **Recomendación:** Mantener y mejorar la **MLP tabular actual (Opción A)** sobre los registros vitales armonizados (y solo usar LSTM si en una fase futura se obtienen datos longitudinales reales hospitalarios ecuatorianos con autorización institucional/ética). Ver detalle completo en el informe de viabilidad.

## Ronda de mejora focalizada (`experimentos_v4.json`, 27 de diciembre de 2026)

- **Protocolo:** Partición temporal fija sobre `ENV_2024.csv` (`mes 1-8` train `142,133`; `mes 9` calibración `18,204`; `mes 10` validación `17,648`; `mes 11-12` prueba interna Ecuador `33,153`, prevalencia `8.09%`), comparando en idéntica partición frente a `v3.0.0-dl`.
- **Resultados en prueba Ecuador (`mes 11-12`, `n=33,153`):**
  - `v3.0.0-dl` (solo Intl, `thr=0.15`): Acc `0.8469`, Recall `0.2513` (`674` TP, `2,008` FN), Prec `0.1801`, F1 `0.2098`, ROC-AUC `0.6097`, PR-AUC `0.2061`, Brier `0.0702`, ECE `0.0377`.
  - `A1` (solo Ecuador 8 cols, `thr=0.17`): Acc `0.9215`, Recall `0.1409` (`378` TP, `2,304` FN), Prec `0.5575`, F1 `0.2250`, ROC-AUC `0.6178`, PR-AUC `0.2097`, Brier `0.0689`, ECE `0.0144`.
  - `A2` (solo Ecuador + `etnia`, `area_res`, `sabe_leer`, `nac_mad`, `thr=0.13`): Acc `0.9104`, Recall `0.1614` (`433` TP, `2,249` FN), Prec `0.3749`, F1 `0.2257`, ROC-AUC `0.6162`, PR-AUC `0.2114`, Brier `0.0688`, ECE `0.0117`.
  - `B` (combinado Intl+EC + Platt, `thr=0.09`): Acc `0.8885`, Recall `0.1972` (`529` TP, `2,153` FN), Prec `0.2551`, F1 `0.2225`, ROC-AUC `0.6029`, PR-AUC `0.2075`, Brier `0.0687`, ECE `0.0086`. En prueba Intl (`n=79,670`): Acc `0.7918`, ROC-AUC `0.6289`.
  - `C` (combinado `class_weight` + Platt, `thr=0.09`): Acc `0.8992`, Recall `0.1805`, Prec `0.2971`, F1 `0.2245`, ROC-AUC `0.6012`, PR-AUC `0.2086`, Brier `0.0687`.
  - `D` (ensamble 3 MLPs sobre B, `thr=0.11`): Acc `0.9104`, Recall `0.1607`, Prec `0.3748`, F1 `0.2249`, ROC-AUC `0.6017`, PR-AUC `0.2068`, Brier `0.0687`.
- **Decisión:** Se **conserva `v3.0.0-dl` como modelo activo** de la aplicación y del despliegue. Aunque `A1`/`A2`/`B`/`C` mejoran la calibración en Ecuador (Brier `0.0687–0.0689`, ECE `0.0086–0.0144`) y elevan la precisión/accuracy al elegir umbrales más restrictivos, todos reducen el recall en Ecuador (`14.1%–19.7%` vs `25.1%`) y no superan el techo de discriminación (`ROC-AUC` ~`0.60–0.62`, `PR-AUC` ~`0.207–0.211`) impuesto por la ausencia de variables clínicas longitudinales. El ensamble `D` tampoco superó a una sola MLP.

## Ampliación de datos y Líneas A y B (`experimentos_lineas_ab.json`, 27 de diciembre de 2026)

- **Nuevas fuentes oficiales abiertas descargadas y verificadas:**
  - `INEC_ENV_2023` (`inec_nacidosvivos_2023.csv`, `241,295` registros, `232,283` válidos).
  - `INEC_ENV_2025` (`Datos_abiertos_ENV_EDF_2025.zip`, `210,925` registros, `205,151` válidos, prevalencia `8.02%`, con `edad_mad_r` recodificada en menores de 18 años) reservada como **cohorte anual intacta** para evaluación final.
- **Línea A (8 variables comunes, prueba intacta Ecuador 2025, `n=205,151`):**
  - `v3.0.0-dl` (`thr=0.15`): Acc `0.8570`, Recall `0.2119` (`3,485` TP, `12,960` FN), Prec `0.1755`, F1 `0.1920`, ROC-AUC `0.5942`, PR-AUC `0.1879`, Brier `0.0705`, ECE `0.0349`.
  - `A_ec_23_24` (solo EC 2023+2024 mes 1–8): con umbral F1 (`0.11`), Acc `0.8901`, Recall `0.1844`, Prec `0.2493`, F1 `0.2120`, ROC-AUC `0.6141`, Brier `0.0693`, ECE `0.0050`. Con umbral de sensibilidad comparable (`0.09`), Acc `0.8452`, Recall **`0.2575`** (`4,235` TP, `12,210` FN), F1 `0.2106`.
  - `A_comb_23_24_platt` (BR+US+EC 23+24 + Platt en EC mes 9): con umbral F1 (`0.10`), Acc `0.8888`, Recall `0.1841`, Prec `0.2438`, F1 `0.2098`, ROC-AUC `0.6081`, PR-AUC **`0.1956`**, Brier **`0.0690`**, ECE `0.0065`.
- **Línea B (CDC ampliado, estudio separado EE. UU., `n=40,603` en test mes 11–12):**
  - `B0` (8 columnas comunes): Acc `0.8836`, Recall `0.2228` (`954` TP), F1 `0.2875`, ROC-AUC `0.6524`, PR-AUC `0.2818`.
  - `B1` (16 columnas añadiendo `RF_PPTERM`, `RF_PDIAB`, `RF_PHYPE`, `RF_CESARN`, `BMI`, `CIG0_R`, `RF_INFTR`, `ILP_R11`): Acc `0.8509`, Recall **`0.3829`** (`1,639` TP), F1 **`0.3512`**, ROC-AUC **`0.7001`**, PR-AUC **`0.3326`**, Brier `0.0829`.
- **Estado de la app:** Se mantiene `v3.0.0-dl` en GitHub/Render sin alterar el despliegue; `A_ec_23_24` / `A_comb_23_24_platt` quedan documentados y listos por si el usuario autoriza promover una v4 orientada a Ecuador.

## Ejecución controlada del modelo ecuatoriano (`A_ec_23_24_controlado` / `4.0.0-ec-ctrl`, 27 de diciembre de 2026)

- **Script y notebook:** `src/training/train_ecuador_controlled.py` y `notebooks/ecuador_a_ec_23_24.ipynb` (`run_id`: `20261227T202242Z`).
- **Artefactos independientes (sin sobrescribir `v3.0.0-dl`):** `artifacts/ecuador_a_ec_23_24/` (`mlp_ec_23_24.keras`, `mlp_ec_23_24_weights.npz` con diferencia máxima `2.24e-08` frente a `.keras`, `preprocessor_ec_23_24.joblib`, `schema_ec_23_24.json`, `resultados_ec_23_24.json`, gráficas).
- **Filtros por año de nacimiento (`anio_nac`) y `sem_gest`:**
  - `ec_2023`: `241,295` brutos → `238,772` con `anio_nac == 2023` → `230,702` válidos (`18,031` prematuros, `7.82%`).
  - `ec_2024`: `217,986` brutos → `215,714` con `anio_nac == 2024` → `209,492` válidos (`16,472` prematuros, `7.86%`).
  - `ec_2025_subconjunto`: `210,925` brutos → `208,985` con `anio_nac == 2025` → `203,918` válidos (`16,382` prematuros, `8.03%`).
- **Particiones de desarrollo:** `train` (`ec_23 + ec_24 mes 1–8`, `n = 372,132`), `early_stopping` (`ec_24 mes 9`, `n = 17,866`), `validación` (`ec_24 mes 10`, `n = 17,415`), `ec_24 mes 11–12` (`n = 32,781`, no usado en entrenamiento).
- **Validación (`ec_24 mes 10`, `n = 17,415`, prevalencia `7.91%`):**
  - `umbral = 0.09` (sensibilidad): Acc `0.8055`, Recall `0.2968`, Especificidad `0.8492`, Precisión `0.1446`, F1 `0.1945`, ROC-AUC `0.5987`, PR-AUC `0.1948`, Brier `0.0685`, ECE `0.0042`, CM `[[13618, 2419], [969, 409]]`.
  - `umbral = 0.11` (máx F1): Acc `0.8907`, Recall `0.1916`, Especificidad `0.9507`, Precisión `0.2505`, F1 `0.2171`, CM `[[15247, 790], [1114, 264]]`.
- **Evaluación adicional exploratoria en nacimientos de 2025 (`anio_nac == 2025`, `n = 203,918`, `16,382` prematuros, prevalencia `8.03%`):**
  - `A_ec_23_24_controlado` (`umbral = 0.09`): Acc `0.8188`, Recall `0.2870` (`4,702` TP, `11,680` FN), Especificidad `0.8653`, Precisión `0.1569`, F1 `0.2029`, ROC-AUC `0.6096`, PR-AUC `0.1824`, Brier `0.0697`, ECE `0.0041`, CM `[[162275, 25261], [11680, 4702]]`.
  - `A_ec_23_24_controlado` (`umbral = 0.11`): Acc `0.8908`, Recall `0.1817` (`2,977` TP, `13,405` FN), Especificidad `0.9528`, Precisión `0.2516`, F1 `0.2110`, CM `[[178683, 8853], [13405, 2977]]`.
  - `v3.0.0-dl` (`umbral = 0.15`): Acc `0.8577`, Recall `0.2119` (`3,472` TP, `12,910` FN), Especificidad `0.9141`, Precisión `0.1772`, F1 `0.1930`, ROC-AUC `0.5945`, PR-AUC `0.1885`, Brier `0.0706`, ECE `0.0347`, CM `[[171419, 16117], [12910, 3472]]`.
- **Limitaciones y estado:** Los resultados de 2025 ya se habían consultado previamente, por lo que esta evaluación es adicional/exploratoria (no prueba intacta). La ausencia de identificador de madre/embarazo impide descartar repetición de madres entre años. Se mantiene `v3.0.0-dl` activa en la aplicación, GitHub y Render pendiente de revisión y decisión del usuario.

## Investigación de fuentes ecuatorianas adicionales y experimento ENDI R2 (27 de diciembre de 2026)

- **Egresos Hospitalarios 2024 (`datosabiertos.gob.ec` / INEC catálogo `1151`, `1,132,667` egresos, `38` variables):** Descartado para predicción prenatal individual; no contiene identificador de persona/madre, enlace oficial con Nacidos Vivos, semanas de gestación ni antecedentes maternos previos (solo `cau_cie10` como diagnóstico definitivo al alta).
- **ENDI R2 2023-2024 (`2.Datos_abiertos_ENDI_R2.zip` + `Guia_BDD_ENDI_R2.pdf`):** Descargada y verificada. Contiene `22,188` registros en `f2_salud_ninez` (`19,846` madres únicas `ord_hijo == 1`; `19,823` válidos con `1,346` prematuros, `6.79 %`). **No contiene** diabetes, hipertensión, preeclampsia, parto prematuro previo ni `pluralidad`; sí aporta variables de proceso prenatal `< 20` semanas (`f2_s4b_405`, `408`, `415`, `418_a`, `420_a`, `422_a`), intención del embarazo (`f2_s4a_403`) y nivel socioeconómico (`quintil`, `etnia`, `area`, `region`).
- **Experimento focalizado (`src/training/train_endi_experiment.py`, `notebooks/endi_r2_experimento.ipynb`, `artifacts/endi_r2_experimento/`):** Partición agrupada por `id_upm` (`12,685` train / `3,170` val / `3,968` test con `271` prematuros).
  - `A_base` (MLP, 5 vars): Test `ROC-AUC = 0.5358` (ponderado `0.5583`), `PR-AUC = 0.0802`.
  - `B_ampliado` (MLP, 17 vars `< 20` sem): Test `ROC-AUC = 0.5811` (ponderado `0.5522`), `PR-AUC = 0.0978`; Regresión Logística alcanzó `ROC-AUC = 0.6050`, `PR-AUC = 0.1016`.
- **Decisión:** Aunque las variables `< 20` sem de ENDI R2 mejoran sobre `A_base` dentro de la encuesta, persiste un techo de discriminación (`ROC-AUC ~0.58–0.61`) por ausencia de antecedentes clínicos maternos y menor tamaño muestral. Se **conserva `v3.0.0-dl` como modelo activo** y se mantienen `A_ec_23_24_controlado` y ENDI R2 como experimentos comparativos sin modificar la app ni el despliegue.

## Revisión de nuevos candidatos y experimento CDC multi-año no visto (27 de diciembre de 2026)

- **Candidato 1 (Mendeley `4kdp62pshs/1`, DOI `10.17632/4kdp62pshs.1`):** Verificado vía API oficial que solo contiene 4 scripts `.txt` (`Adaboost.txt`, `Bayes.txt`, `logistics.txt`, `SVM.txt`, 2.9–7.2 KB); **no incluye microdatos ni registros de los 5,411 participantes** (no viable; además las descargas están protegidas por Cloudflare).
- **Candidato 2 (Mendeley `z3ychcthm2/3`, DOI `10.17632/z3ychcthm2.3`, SINASC Pernambuco 2018–2022, PLOS ONE `0316574`):** Bloqueado por desafío Cloudflare (`403`) en descarga directa; además el estudio usa atributos rutinarios SINASC (sin historia clínica) y clasifica `<= 37` semanas como prematuro (distinto a `< 37`).
- **Verificación de `perdidas_previas` en diccionarios oficiales:** Se confirmó que `QTDFILMORT` (SINASC) mide solo pérdidas fetales/abortos, mientras `PRIORDEAD + PRIORTERM` (CDC) y `hij_vivm + hij_nacm` (INEC) incluyen nacidos vivos fallecidos posteriormente.
- **Candidato 3 — Experimento CDC Multi-Año no visto (`src/training/train_cdc_multiyear.py`, `notebooks/cdc_multiyear_experimento.ipynb`, `artifacts/cdc_multiyear/`):** Descargados `Nat2022us.zip` (`222.1 MB`) y `Nat2023us.zip` (`229.5 MB`) desde `ftp.cdc.gov`. Entrenamiento en CDC 2022 (`300,000`), validación en CDC 2023 m1–8 (`95,861` + `103,258`) y prueba intacta en **CDC 2023 m9–12** (`n = 100,881`, `10,554` prematuros, prevalencia `10.46 %`, trivial mayoritaria `89.54 %`):
  - `CDC-A` (8 comunes, MLP `thr=0.14`): Acc `0.8740`, Recall `0.2604` (`2,748` TP, `4,907` FP, `FP/TP=1.79`), Prec `0.3590`, F1 `0.3018`, ROC-AUC `0.6581`, PR-AUC `0.2925`, Brier `0.0838`, ECE `0.0062`.
  - `CDC-B` (16 clínicas pre-embarazo, MLP `thr=0.16`): Acc `0.8657` (`0.8693` train, `0.8659` val), **Recall `0.3546`** (`3,742` TP, `+994` positivos detectados vs 8 cols; `6,741` FP, `FP/TP=1.80`), Prec `0.3570`, **F1 `0.3558`**, **ROC-AUC `0.7053`**, **PR-AUC `0.3387`**, **Brier `0.0817`**, **ECE `0.0041`** (`diff_npz_vs_keras = 2.98e-08`). `HistGradientBoosting` alcanzó `ROC-AUC = 0.7089`, `PR-AUC = 0.3417`.
- **Estado de la app:** Se mantiene **`v3.0.0-dl`** activa en `app.py`, GitHub (`107c6e9`) y Render; `CDC-B` demuestra que el salto de recall (`26.0 % -> 35.5 %`) proviene de los antecedentes clínicos pre-embarazo, los cuales no existen en las fuentes abiertas actuales de Ecuador.

## Integración de demostración clínica internacional CDC-B en la aplicación (27 de diciembre de 2026)

- **Módulo añadido:** `src/cdc_clinical.py` (contrato de las 16 variables reales de `CDC-B`, validación estricta fila/columna e inferencia ligera mediante `artifacts/cdc_multiyear/mlp_cdc_16cols_weights.npz` + `preprocessor_cdc_16cols.joblib` sin cargar TensorFlow).
- **Interfaz en `app.py`:** Nueva pestaña separada `"Demostración clínica internacional (CDC)"` con formulario de 16 variables, carga de casos sintéticos A y B, descarga de plantilla CSV sintética, evaluación por lote en memoria y tabla/matrices reales de `CDC 2022 → 2023` no visto (`v3.0.0-dl` permanece intacta en las primeras 3 pestañas).
- **Estado de despliegue:** Cambios listos localmente para revisión; **no** se ha modificado GitHub ni Render sin autorización del usuario.
