# Fuentes y datos

## Fuentes oficiales identificadas

- Ecuador, INEC, Nacidos Vivos 2024: https://anda.inec.gob.ec/anda5/index.php/catalog/1160
- Diccionario ecuatoriano: https://anda.inec.gob.ec/anda5/index.php/catalog/1160/data-dictionary
- Acceso a microdatos y condiciones: https://anda.inec.gob.ec/anda5/index.php/catalog/1160/get-microdata
- Brasil, SINASC, catálogo: https://dadosabertos.saude.gov.br/dataset/sistema-de-informacao-sobre-nascidos-vivos-sinasc
- Brasil 2024, recurso JSON: https://dadosabertos.saude.gov.br/dataset/sistema-de-informacao-sobre-nascidos-vivos-sinasc/resource/8087c41d-873f-4164-b4dc-0ddd349e180c
- Brasil, diccionario: https://dadosabertos.saude.gov.br/dataset/sistema-de-informacao-sobre-nascidos-vivos-sinasc/resource/2b5225fd-520d-4e5b-92e8-d7c801d16090
- Estados Unidos, CDC/NCHS natalidad y guías anuales: https://www.cdc.gov/nchs/data_access/vitalstatsonline.htm

Fuentes identificadas y documentación revisada, pero microdatos no descargados ni mapeados en este paquete. El INEC indica condiciones que restringen redistribución y uso individual; leerlas antes de acceder. No incluir la base en ZIP ni repositorio, ni asumir que el acceso o redistribución está autorizado. SINASC 2024 figura como recurso JSON; validar tamaño, formato y documentación. CDC 2024 tiene ZIP y guía en el portal. Anotar licencia y procedencia para cada versión. Buscar fuentes adicionales solo si aportan variables compatibles, documentación y datos legales; no incluir fuentes por cantidad.

## Matriz inicial, nombres finales por confirmar

| Concepto | INEC | SINASC y CDC | Uso propuesto |
| --- | --- | --- | --- |
| Semanas de gestación | Documentada | Confirmar definición exacta y códigos | Solo construir objetivo, no predictor |
| Edad materna | Documentada | Verificar codificación | Candidata, disponible al inicio |
| Educación materna | Documentada | Armonizar categorías | Candidata si disponible en horizonte |
| Embarazos y partos previos | Existen campos de antecedentes | Verificar definición y si incluyen embarazo actual | Solo tras validar |
| Controles prenatales totales | Total durante embarazo | Verificar definición | Excluir de predicción temprana |
| Peso, talla, Apgar, vía de parto | Al nacimiento | Pueden existir | Excluir de predictores |

No afirmar disponibilidad de variables clínicas, horizonte exacto o compatibilidad sin inspección. Etiqueta <37 semanas y >=37 semanas solo si edad válida y comparable; marcar que >=37 incluye posteriores a término. Si un dataset solo ofrece rangos que cruzan el límite de 37 semanas, excluir registros ambiguos o elegir otra fuente; no atribuir semanas inexistentes. Especificar semanas completas y codificación. Nacidos vivos no representan todos los embarazos.

## Unificación y evaluación

Hacer experimento Ecuador independiente y experimento combinado internacional o internacional más Ecuador de entrenamiento, si las condiciones permiten. Primero separar por país/año y preferentemente persona/embarazo cuando exista identificador fiable. Reservar prueba ecuatoriana antes de combinar; evitar duplicados y hermanos del mismo embarazo entre conjuntos cuando sea posible. Si no hay ID confiable, documentar riesgo; no usar atributos sensibles para crear coincidencias que permitan reidentificar. Mantener trazabilidad de fuente y distribución por origen y no dejar que una fuente mayor domine sin analizar. Identificar si registros son por nacimiento o embarazo, nacimientos múltiples y su efecto en métricas. Mantener al menos evaluación de Ecuador separada de la selección; las cifras internacionales no sustituyen validación ecuatoriana.
