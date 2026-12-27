"""Esquema canónico compartido entre preparación, entrenamiento e inferencia."""

TARGET_COL = "prematuro"
POSITIVE_LABEL = 1
POSITIVE_NAME = "Prematuro (<37 semanas)"
NEGATIVE_NAME = "A término (>=37 semanas)"

NUMERIC_FEATURES = [
    "edad_madre",
    "embarazos_previos",
    "partos_previos",
    "hijos_vivos_previos",
    "perdidas_previas",
]

CATEGORICAL_FEATURES = [
    "estado_civil",
    "nivel_educacion",
    "pluralidad",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ESTADO_CIVIL_LABELS = {
    1: "Casada o en unión",
    0: "No unida (soltera, separada, divorciada, viuda)",
    -1: "Desconocido",
}

NIVEL_EDUCACION_LABELS = {
    0: "Sin escolaridad o primaria",
    1: "Básica o secundaria incompleta",
    2: "Secundaria completa / bachillerato",
    3: "Superior incompleta o técnica",
    4: "Superior completa o postgrado",
    -1: "Desconocido",
}

PLURALIDAD_LABELS = {
    1: "Simple (1 feto)",
    2: "Doble (gemelar)",
    3: "Triple o más",
    -1: "Desconocido",
}

FEATURE_CONSTRAINTS = {
    "edad_madre": {"min": 10, "max": 56, "default": 26},
    "embarazos_previos": {"min": 0, "max": 20, "default": 1},
    "partos_previos": {"min": 0, "max": 20, "default": 1},
    "hijos_vivos_previos": {"min": 0, "max": 20, "default": 1},
    "perdidas_previas": {"min": 0, "max": 20, "default": 0},
}
