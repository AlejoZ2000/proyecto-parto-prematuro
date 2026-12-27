# Proyecto de parto prematuro

Prototipo académico reproducible (Deep Learning 2) para estudiar la relación entre factores maternos, antecedentes obstétricos previos y pluralidad con nacimientos prematuros (`<37` semanas de gestación), utilizando registros públicos oficiales de nacidos vivos.

> **Aviso:** Prototipo académico experimental. No tiene uso clínico ni realiza diagnóstico.

## Estructura principal

- `src/schema.py`: esquema canónico compartido entre datos, entrenamiento e inferencia.
- `src/data/prepare_datasets.py`: armonización en streaming de SINASC (Brasil 2024) y CDC/NCHS (EE. UU. 2024).
- `src/training/train_and_eval.py`: preprocesamiento ajustado en entrenamiento, comparación de Regresión Logística, HistGradientBoosting y MLP Keras, selección en validación y evaluación final.
- `src/inference.py`: inferencia compartida con validación estricta de esquema.
- `app.py`: aplicación web Streamlit (evaluación individual, lote CSV en memoria y resultados reales).
- `notebooks/entrenamiento_parto_prematuro.ipynb`: notebook reproducible ejecutado.
- `artifacts/`: modelo seleccionado, preprocesador, métricas (`resultados.json`) y gráficas.
- `evidence/`: manifiesto de fuentes, matriz de compatibilidad y resumen agregado sin microdatos.

## Instalación y ejecución local (Windows)

Para ejecutar solo la aplicación web (entorno ligero):

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Para reproducir preparación de datos y entrenamiento completo:

```powershell
pip install -r requirements-train.txt
python -m src.data.prepare_datasets
python -m src.training.train_and_eval
```

## Despliegue en Render

Se incluye `render.yaml` configurado para servicio web Python (`plan: free`) con el comando:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
```

El modelo seleccionado (`hist_gradient_boosting`, 178 KB) y su preprocesador (3.6 KB) no cargan TensorFlow en el proceso web, manteniendo un pico de RAM de ~60.6 MB al cargar artefactos. No publicar ni subir microdatos de `data/raw/` o `data/processed/` a repositorios públicos.
