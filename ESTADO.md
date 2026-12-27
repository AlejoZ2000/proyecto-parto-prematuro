# Estado del proyecto

Fecha inicial: 27 de diciembre de 2026.
Última actualización: 27 de diciembre de 2026.

- [x] Propuesta y revisión científica incorporadas al paquete; seleccionado **Wong et al. (2022)** (`doi:10.1038/s41598-022-23782-w`) como referencia tabular para MLP con `class_weight`.
- [x] Fuentes oficiales identificadas y descargadas: SINASC Brasil 2024 (`2,389,325` filas), CDC EE. UU. 2024 (`3,638,436` filas) e INEC Ecuador ENV 2024 (`217,986` filas, Banco de Datos Abiertos CC BY 4.0).
- [x] Variables homologadas y horizonte definido (`evidence/manifiesto_fuentes.csv`, `evidence/matriz_variables.csv`), corrigiendo `hij_viv - p_emb` en INEC para partos múltiples.
- [x] Particiones temporales estrictas por mes de nacimiento (`mes 1-8` train, `mes 9-10` val, `mes 11-12` test) sobre muestra balanceada de `500,000` registros (`250,000` por país).
- [x] Modelo Deep Learning `mlp_wong_128_64_32_cw` (`v2.0.0-dl`) entrenado, seleccionado en validación, exportado en `.keras` y `.npz` equivalente (`diff = 8.94e-08`), conservando `artifacts/results/resultados_v1_hgb.json` para trazabilidad.
- [x] Notebook actualizado ejecutado (`notebooks/entrenamiento_parto_prematuro.ipynb`) con salidas reales y código sin comentarios.
- [x] Aplicación actualizada (`app.py`, `src/inference.py`) con validación estricta de CSV (celdas vacías vs texto inválido, límite 10 MB / 50,000 filas) y gráficas Base64 inline.

## Resultados reales v2.0.0-dl (ejecución `20261227T073505Z`, `mlp_wong_128_64_32_cw`, umbral `0.53`)

- **Comparación en validación (meses 9–10):**
  - `logistic_regression_ref`: ROC-AUC `0.6281`, PR-AUC `0.2524`, F1 `0.2613`.
  - `hist_gradient_boosting_ref`: ROC-AUC `0.6395`, PR-AUC `0.2644`, F1 `0.2724`.
  - `mlp_base_64_32`: ROC-AUC `0.6414`, PR-AUC `0.2647`, F1 `0.2730`.
  - `mlp_wong_128_64_32_cw` (seleccionada): ROC-AUC `0.6416`, PR-AUC `0.2655`, F1 `0.2724`.
- **Desempeño con umbral congelado (`0.53`):**
  - Entrenamiento (`n=337,027`): Accuracy `0.8237`, Recall `0.2863`, Especificidad `0.8948`, Precision `0.2647`, F1 `0.2751`, ROC-AUC `0.6377`, PR-AUC `0.2730`, Brier `0.2152`.
  - Validación (`n=83,303`): Accuracy `0.8335`, Recall `0.2918`, Especificidad `0.8983`, Precision `0.2554`, F1 `0.2724`, ROC-AUC `0.6416`, PR-AUC `0.2655`, Brier `0.2135`.
  - Prueba interna (`n=79,670`): Accuracy `0.8296`, Recall `0.2870`, Especificidad `0.8961`, Precision `0.2531`, F1 `0.2690`, ROC-AUC `0.6360`, PR-AUC `0.2658`, Brier `0.2146`, Matriz `[[63595, 7370], [6207, 2498]]`.
  - Prueba Brasil (`n=38,456`): Accuracy `0.8084`, Recall `0.2698`, ROC-AUC `0.6008`, PR-AUC `0.2364`.
  - Prueba EE. UU. (`n=41,214`): Accuracy `0.8494`, Recall `0.3041`, ROC-AUC `0.6641`, PR-AUC `0.2958`.
  - Reevaluación exploratoria Ecuador INEC ENV 2024 (`n=211,138`, prevalencia `7.83%`): Accuracy `0.8478`, Recall `0.2469`, Especificidad `0.8989`, Precision `0.1718`, F1 `0.2026`, ROC-AUC `0.6024`, PR-AUC `0.1953`, Brier `0.2188`, Matriz `[[174921, 19683], [12452, 4082]]`. *(Nota: se marca como reevaluación exploratoria por haberse consultado `ENV_2024.csv` en la v1).*

## Despliegue

- **Repositorio GitHub:** `https://github.com/AlejoZ2000/proyecto-parto-prematuro` (v1 publicada; cambios v2 listos en local pendientes de autorización del usuario para push/redeploy).
- **Servicio Render:** `https://parto-prematuro-prototipo.onrender.com` (plan Free).
