# Estado del proyecto

Fecha inicial: 27 de diciembre de 2026.
Última actualización: 27 de diciembre de 2026.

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
- **Cambios `v3.0.0-dl`:** Verificados en local y pendientes de autorización del usuario para `git push` y redeploy en Render.
