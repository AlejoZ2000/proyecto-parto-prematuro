# Estado del proyecto

Fecha inicial: 27 de diciembre de 2026.
Última actualización: 27 de diciembre de 2026.

- [x] Propuesta y revisión científica incorporadas al paquete.
- [x] Fuentes oficiales identificadas y términos de acceso del INEC localizados.
- [x] Bases internacionales abiertas y diccionarios descargados y comprobados (SINASC Brasil 2024: `2,389,325` filas; CDC EE. UU. 2024: `3,638,436` filas).
- [x] Base INEC Ecuador 2024 descargada (`217,986` filas, `211,138` válidas) y evaluada como prueba externa independiente.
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
  - Prueba externa Ecuador INEC ENV 2024 (`n=211,138`, prevalencia `7.83%`): Accuracy `0.8466`, Recall `0.2491`, Especificidad `0.8973`, Precision `0.1709`, F1 `0.2027`, ROC-AUC `0.5981`, PR-AUC `0.1929`, Brier `0.0686`, Matriz `[[174625, 19979], [12415, 4119]]`.
- **Brecha frente a la meta de accuracy > 0.85:** Con umbral estándar `0.50`, los modelos superan `0.899` de accuracy en validación por el desbalance (~10.7% positivos), pero con recall mínimo; al ajustar el umbral en validación (`0.14`) para equilibrar F1 y recall, el accuracy queda en `0.8428` (val), `0.8393` (test) y `0.8466` (Ecuador externa). La limitación principal es el uso exclusivo de 8 variables basales y antecedentes obstétricos previos armonizables con INEC, sin biomarcadores clínicos ni datos longitudinales.

## Mejora visual de la aplicación

- Se reorganizó `app.py` con una cabecera, estilos adaptables, instrucciones para las evaluaciones y explicaciones de métricas y matrices, sin cambiar el modelo ni los cálculos.
- Verificación con Streamlit AppTest: carga inicial, ejemplo sintético y predicción individual sin excepciones. La plantilla sintética produjo dos predicciones mediante el flujo compartido de validación e inferencia. La limpieza de un directorio temporal del entorno mostró un aviso de permisos al finalizar.
- Pendiente: comprobación visual en navegador y actualización del servicio de Render por el usuario.

## Legibilidad de resultados

- `app.py` muestra la clasificación completa en un bloque propio, permite consultar métricas por modelo y conjunto, presenta matrices y gráficas con más espacio y ofrece detalle por fila del CSV.
- AppTest verificó la carga, el ejemplo sintético y la predicción individual sin excepciones; la inferencia de lote produjo dos filas. El entorno notificó un problema de permisos al limpiar un directorio temporal al finalizar.
- La comprobación visual en navegador quedó pendiente: el servidor local rechazó la conexión. También queda pendiente comprobar la vista móvil y la carga de CSV desde el navegador.

## Despliegue realizado

- **Repositorio GitHub:** `https://github.com/AlejoZ2000/proyecto-parto-prematuro` (rama `main`).
- **Servicio Render:** `https://parto-prematuro-prototipo.onrender.com` (plan Free; suspensión tras inactividad de 15 min, sistema de archivos efímero, ~60.6 MB de RAM al cargar artefactos).
