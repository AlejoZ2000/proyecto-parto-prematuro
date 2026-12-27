"""Esquema canónico compartido entre preparación, entrenamiento e inferencia."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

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

DERIVED_NUMERIC = [f"{c}_faltante" for c in NUMERIC_FEATURES] + [
    "es_primigesta",
    "es_nulipara",
    "ratio_perdidas",
    "edad_menor_18",
    "edad_mayor_35",
]


class ObstetricFeatureEngineer(BaseEstimator, TransformerMixin):
    """Genera indicadores de valores faltantes y relaciones obstétricas basales sin fuga."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=FEATURE_COLUMNS)
        out = df[FEATURE_COLUMNS].copy()
        for col in NUMERIC_FEATURES:
            out[f"{col}_faltante"] = out[col].isna().astype(float)
        emb = out["embarazos_previos"].fillna(0.0)
        par = out["partos_previos"].fillna(0.0)
        perd = out["perdidas_previas"].fillna(0.0)
        edad = out["edad_madre"].fillna(26.0)
        out["es_primigesta"] = (emb == 0).astype(float)
        out["es_nulipara"] = (par == 0).astype(float)
        out["ratio_perdidas"] = perd / np.maximum(1.0, emb)
        out["edad_menor_18"] = (edad < 18).astype(float)
        out["edad_mayor_35"] = (edad >= 35).astype(float)
        return out
