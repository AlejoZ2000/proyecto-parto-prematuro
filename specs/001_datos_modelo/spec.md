# Spec 001: datos, entrenamiento y evaluación

## Requisitos

R1. Obtener microdatos autorizados y documentación de INEC, comparar con SINASC y CDC y fuentes adicionales útiles. Registrar términos, formato, fecha y checksum. R2. Justificar la población, unidad y momento de predicción; si no es posible establecer horizonte prenatal, declarar análisis retrospectivo. R3. Crear etiqueta de prematuridad con regla documentada y excluir información posterior o derivada. R4. Armonizar solo variables comparables y documentar conversiones y desconocidos. R5. Ensayar dataset nacional y combinación internacional si es apropiada; reservar prueba ecuatoriana independiente. R6. Entrenar regresión logística, referencia de árboles y MLP; comparar con igual partición. R7. Guardar modelo seleccionado, preprocesador y métricas reales. R8. Notebook en Colab ejecutado, Markdown explicativo antes de cada bloque, código sin comentarios, con gráficas de pérdida y accuracy para entrenamiento y validación y comparaciones cuando disponibles.

## Criterios de aceptación

- Esquema, fuente y horizonte verificables, sin variables que revelen resultado.
- Validación y prueba no participan en ajuste de transformaciones, ponderaciones ni selección. Estratificar si procede; agrupar por madre/embarazo cuando exista identificador fiable; evaluar por temporalidad cuando sea posible.
- Protocolo fija por anticipado la prueba final. La selección de arquitectura, pesos y umbral se efectúa solo en entrenamiento/validación. Reportar muestra, prevalencia y conteos por fuente y partición.
- Mostrar accuracy entrenamiento y validación, y evaluación final con accuracy, recall, especificidad, precision, F1, ROC-AUC, PR-AUC, calibración y matriz. Objetivo >0.85 entrenamiento y validación; informar también accuracy de prueba sin tratarla como cifra a optimizar. Si no se alcanza, registrar valor real, razón probable y siguiente mejora concreta. Buenas métricas no prueban ausencia de sesgo.
- Reportar proporción y desempeño por país, y grupos pertinentes con tamaños y cautela cuando haya suficientes registros. Sin afirmar equidad perfecta.
- Verificar que las predicciones de una muestra controlada coinciden antes y después de guardar modelo/preprocesador. El reporte corresponde al modelo exportado, misma versión, partición y umbral.
