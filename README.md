# Proyecto de parto prematuro

Prototipo académico reproducible (Deep Learning 2) para estudiar la relación entre factores maternos, antecedentes obstétricos previos y pluralidad con nacimientos prematuros (`<37` semanas de gestación), utilizando registros públicos oficiales de nacidos vivos.

> **Aviso:** Prototipo académico experimental (análisis retrospectivo sobre registros de nacidos vivos). No tiene uso clínico ni realiza diagnóstico.

## Fundamento científico

Basado en una adaptación inspirada para datos tabulares de **Wong et al. (2022)** (*"Development of prognostic model for preterm birth using machine learning in a population-based cohort of Western Australia births between 1980 and 2015"*, *Scientific Reports*, DOI: `10.1038/s41598-022-23782-w`), empleando una red neuronal **MLP** tabular (`v3.0.0-dl`, `128-64-32`, sin `class_weight`, umbral `0.15`) comparada frente a una MLP con `class_weight='balanced'` (adaptación propia), Regresión Logística y HistGradientBoosting sobre la misma partición temporal estricta por mes de nacimiento. Se incluye además una demostración académica separada con el modelo clínico `CDC-B` (16 variables, EE. UU.) usando casos sintéticos.

## Estructura principal

- `src/schema.py`: esquema canónico compartido entre datos, entrenamiento e inferencia.
- `src/data/prepare_datasets.py`: armonización en streaming de SINASC (Brasil 2024) y CDC/NCHS (EE. UU. 2024).
- `src/data/ecuador_eval.py`: adaptador y reevaluación exploratoria sobre INEC Ecuador (ENV 2024).
- `src/training/train_and_eval.py`: preprocesamiento ajustado en entrenamiento, comparación de modelos, selección de MLP en validación y exportación dual (`.keras` + `.npz` equivalente).
- `src/inference.py`: inferencia compartida con validación estricta de CSV (diferenciando celdas vacías de texto inválido con fila y columna).
- `src/cdc_clinical.py`: contrato e inferencia ligera (`.npz`) para la demostración académica del modelo clínico internacional `CDC-B` (16 variables, casos sintéticos).
- `app.py`: aplicación web Streamlit (evaluación individual, lote CSV en memoria, resultados reales de `v3.0.0-dl` y apartado separado de demostración clínica internacional CDC).
- `notebooks/entrenamiento_parto_prematuro.ipynb`: notebook reproducible ejecutado.
- `artifacts/`: modelo Deep Learning seleccionado (`mlp_prematuro.keras` y `mlp_weights.npz`), preprocesador, métricas (`resultados.json` y archivo histórico `resultados_v1_hgb.json`) y gráficas.
- `evidence/`: manifiesto de fuentes, matriz de compatibilidad y resumen agregado sin microdatos.

## Instalación y ejecución local (Windows)

Para ejecutar solo la aplicación web (entorno ligero sin TensorFlow en producción):

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Para reproducir preparación de datos y entrenamiento completo (requiere TensorFlow):

```powershell
pip install -r requirements-train.txt
python -m src.data.prepare_datasets
python -m src.training.train_and_eval
python -m src.data.ecuador_eval
```

## Despliegue en Render

Se incluye `render.yaml` configurado para servicio web Python (`plan: free`) con el comando:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
```

El modelo Deep Learning activo (`mlp_128_64_32_sin_cw`, **v3.0.0-dl**, 8 variables comunes) y la demostración clínica internacional (`CDC-B`, 16 variables EE. UU.) se exportan tanto en formato `.keras` como en pesos ligeros `.npz` verificados numéricamente (`diff < 1e-6`), permitiendo inferencia exacta en Render Free sin cargar TensorFlow en el servidor web. No subir microdatos de `data/raw/` o `data/processed/` a repositorios públicos.
