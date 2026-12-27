# SDD: diseño de la solución

Estado: diseño inicial, sujeto a hallazgos del diccionario y resultados. Objetivo práctico: prototipo web responsive, notebook reproducible y artefactos ligeros con datos de nacidos vivos. El SDD se implementa a través de las specs; si existe discrepancia, prevalecen instrucciones del usuario y prevención de datos engañosos.

## Flujo

Fuentes oficiales -> validación y armonización por país -> particiones inmutables -> preprocesamiento ajustado solo en entrenamiento -> modelos -> validación y selección -> prueba final y prueba externa -> exportación -> aplicación de inferencia y resultados.

## Componentes

- data/: raw local excluido de Git, interim y processed también excluidos si contienen microdatos. Manifiesto registra fuente, URL, versión, fecha, checksum, condiciones, filtros y conteos agregados.
- src/data: lectura, validación y adaptadores por fuente con mapeos documentados. No asumir nombres de campos.
- src/training: partición temporal estricta (meses 1-8 train, mes 9 calibración, mes 10 selección/umbral, meses 11-12 test), ingeniería de características basales sin fuga (`ObstetricFeatureEngineer` en `src/schema.py`), baselines, MLP Deep Learning, evaluación de calibración (Brier, ECE, curva) y evaluación.
- notebooks: preparación y entrenamiento ejecutables en Colab; ejecución secuencial de principio a fin; Markdown antes de cada bloque, código sin comentarios; guardar versiones ejecutadas y salidas verificables. No incrustar identificadores, datos individuales ni secretos.
- artifacts/model: preprocesador y modelo Deep Learning versionados; usar entorno compatible y formatos soportados; cargar solo artefactos propios de confianza. Archivo .keras para MLP (`mlp_prematuro.keras`), exportación ligera de pesos exactos (`mlp_weights.npz`) para inferencia en Render Free sin cargar TensorFlow en el proceso web, y preprocesador con joblib. Comprobar serialización y predicciones idénticas entre entrenamiento, .keras y .npz.
- artifacts/results: métricas agregadas, configuración de clases, umbral elegido en validación, resumen de partición, curvas y matriz de confusión por conjunto; gráficos opcionales si se regeneran desde los archivos.
- app: Streamlit como primera opción por experiencia del equipo, Python y pandas; ejecución local en Windows y navegador móvil. Mantener inferencia separada de interfaz. Evaluar uso de recursos reales antes de elegir servidor Render; no asegurar que el plan gratuito soporte TensorFlow.

## Aplicación

Inicio con finalidad, población y limitaciones breves; formulario basado en esquema confirmado; carga CSV con plantilla generada, validación explícita de columnas, formatos y categorías, mensaje por filas inválidas y sin interpretar la etiqueta como entrada. Descarga de predicciones únicamente para el usuario, sin guardar datos en servidor ni enviar a terceros. Pestaña de resultados con métricas de entrenamiento, validación y prueba claramente diferenciadas, fuente y fecha, matriz etiquetada real/predicha y curvas disponibles; si no existe artefacto real mostrar 'Resultados no disponibles'. Campos y gráficos solo cuando aporten. Datos de demostración sintéticos con marca visible.

Una etiqueta real opcional en CSV permite evaluación adicional SOLO si su definición y tipo coinciden con el manifiesto. Separarla de la inferencia y marcarlo como evaluación del lote; no mezclar con prueba reservada. Mostrar probabilidades y umbral como salida experimental, no como diagnóstico.

## Entrega y despliegue

requirements con versiones compatibles, README de arranque, configuration de puerto proporcionado por entorno, enlazar 0.0.0.0, un proceso y modelo cacheado. Entrenamiento fuera del servidor. Si Render no cabe en RAM, probar exportación ligera o elegir plan viable tras medir; no convertir sin verificar equivalencia. Sistema de archivos efímero: no depender de guardado de archivos subidos. GitHub y despliegue se preparan para posterior autorización.
