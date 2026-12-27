# Estado del proyecto

Fecha inicial: 27 de diciembre de 2026.
Última actualización: 27 de diciembre de 2026.

- [x] Propuesta y revisión científica incorporadas al paquete.
- [x] Fuentes oficiales identificadas y términos de acceso del INEC localizados.
- [x] Bases internacionales abiertas y diccionarios descargados y comprobados (SINASC Brasil 2024: `2,389,325` filas; CDC EE. UU. 2024: `3,638,436` filas).
- [x] Variables homologadas y horizonte definido (`evidence/manifiesto_fuentes.csv`, `evidence/matriz_variables.csv`).
- [x] Particiones temporales estrictas reservadas (`mes 1-8` train, `mes 9-10` val, `mes 11-12` test) sobre muestra balanceada de `500,000` registros (`250,000` por país).
- [x] Modelos entrenados (`LogisticRegression`, `HistGradientBoostingClassifier`, `MLP Keras`), notebook ejecutado (`notebooks/entrenamiento_parto_prematuro.ipynb`) y artefactos exportados (`artifacts/`).
- [x] Aplicación implementada (`app.py`, `src/inference.py`) y verificada funcionalmente.
- [x] Preparación de publicación completada (`requirements.txt`, `requirements-train.txt`, `render.yaml`, `.gitignore`, `README.md`). Pendiente autorización del usuario para crear repositorio remoto o desplegar.

## Resultados reales (ejecución `20261227T054427Z`)

- **Modelo seleccionado en validación (PR-AUC):** `hist_gradient_boosting` (`PR-AUC val = 0.2644`, `ROC-AUC val = 0.6395`, `umbral = 0.14`, frente a `mlp_keras` `PR-AUC val = 0.2591` y `logistic_regression` `PR-AUC val = 0.2524`).
- **Métricas con umbral congelado (`0.14`):**
  - Entrenamiento (`n=337,027`): Accuracy `0.8345`, Recall `0.2719`, Especificidad `0.9089`, Precision `0.2832`, F1 `0.2774`, ROC-AUC `0.6396`, PR-AUC `0.2778`, Brier `0.0947`.
  - Validación (`n=83,303`): Accuracy `0.8428`, Recall `0.2756`, Especificidad `0.9106`, Precision `0.2693`, F1 `0.2724`, ROC-AUC `0.6395`, PR-AUC `0.2644`, Brier `0.0875`.
  - Prueba interna (`n=79,670`): Accuracy `0.8393`, Recall `0.2711`, Especificidad `0.9090`, Precision `0.2675`, F1 `0.2693`, ROC-AUC `0.6340`, PR-AUC `0.2650`, Brier `0.0892`.
  - Prueba Brasil (`n=38,456`): Accuracy `0.8187`, Recall `0.2525`, ROC-AUC `0.5995`, PR-AUC `0.2361`.
  - Prueba EE. UU. (`n=41,214`): Accuracy `0.8584`, Recall `0.2896`, ROC-AUC `0.6618`, PR-AUC `0.2942`.
- **Brecha frente a la meta de accuracy > 0.85:** Con umbral estándar `0.50`, los modelos superan `0.899` de accuracy en validación por el desbalance (~10.7% positivos), pero con recall mínimo; al ajustar el umbral en validación (`0.14`) para equilibrar F1 y recall, el accuracy queda en `0.8428` (val) y `0.8393` (test). La limitación principal es el uso exclusivo de 8 variables basales y antecedentes obstétricos previos armonizables con INEC, sin biomarcadores clínicos ni datos longitudinales.

## Bloqueo externo y siguiente acción

- **Bloqueo Ecuador (INEC ENV 2024):** `get-microdata` en ANDA INEC requiere inicio de sesión y aceptación manual de términos y condiciones por parte del usuario. Si el usuario descarga el archivo a `data/raw/inec/`, se podrá ejecutar la evaluación externa ecuatoriana intacta.
- **Siguiente acción:** Esperar autorización del usuario para crear repositorio en GitHub o desplegar en Render (o recibir el archivo INEC 2024 si decide descargarlo).
