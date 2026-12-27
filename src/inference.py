"""Módulo de inferencia compartida para la aplicación web y pruebas funcionales."""

import json
import os
import joblib
import numpy as np
import pandas as pd

from src.schema import (
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    FEATURE_CONSTRAINTS,
    ESTADO_CIVIL_LABELS,
    NIVEL_EDUCACION_LABELS,
    PLURALIDAD_LABELS,
    TARGET_COL,
)


def load_results_contract(results_path="artifacts/results/resultados.json"):
    if not os.path.exists(results_path):
        return None
    with open(results_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_artifacts(results_path="artifacts/results/resultados.json"):
    contract = load_results_contract(results_path)
    if contract is None:
        raise FileNotFoundError("No existe el contrato de resultados en artifacts/results/resultados.json.")

    prep_path = contract.get("artefacto_preprocesador")
    model_path = contract.get("artefacto_modelo")
    selected_name = contract.get("modelo_seleccionado")

    if not prep_path or not os.path.exists(prep_path):
        raise FileNotFoundError(f"Preprocesador no encontrado: {prep_path}")
    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError(f"Modelo no encontrado: {model_path}")

    preprocessor = joblib.load(prep_path)
    if selected_name == "mlp_keras" or model_path.endswith(".keras"):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        is_keras = True
    else:
        model = joblib.load(model_path)
        is_keras = False

    return {
        "contract": contract,
        "preprocessor": preprocessor,
        "model": model,
        "is_keras": is_keras,
        "threshold": float(contract["umbral_validacion"]),
        "version": contract.get("modelo_version", "N/A"),
    }


def validate_and_prepare_df(df_raw):
    """Valida columnas, tipos y rangos; separa etiqueta opcional si existe."""
    if df_raw is None or df_raw.empty:
        return None, None, ["El conjunto de datos está vacío."]

    missing_cols = [c for c in FEATURE_COLUMNS if c not in df_raw.columns]
    if missing_cols:
        return None, None, [f"Faltan columnas requeridas: {', '.join(missing_cols)}"]

    df = df_raw[FEATURE_COLUMNS].copy()
    errors = []

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bounds = FEATURE_CONSTRAINTS[col]
        invalid_mask = df[col].notna() & ((df[col] < bounds["min"]) | (df[col] > bounds["max"]))
        if invalid_mask.any():
            n_inv = int(invalid_mask.sum())
            errors.append(
                f"Columna '{col}' tiene {n_inv} fila(s) fuera de rango [{bounds['min']}, {bounds['max']}]."
            )

    valid_maps = {
        "estado_civil": set(ESTADO_CIVIL_LABELS.keys()),
        "nivel_educacion": set(NIVEL_EDUCACION_LABELS.keys()),
        "pluralidad": set(PLURALIDAD_LABELS.keys()),
    }
    for col, allowed in valid_maps.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bad_mask = df[col].isna() | (~df[col].isin(allowed))
        if bad_mask.any():
            n_bad = int(bad_mask.sum())
            errors.append(
                f"Columna '{col}' tiene {n_bad} fila(s) con códigos no válidos (permitidos: {sorted(allowed)})."
            )

    y_true = None
    if TARGET_COL in df_raw.columns:
        y_series = pd.to_numeric(df_raw[TARGET_COL], errors="coerce")
        if y_series.isna().any() or (~y_series.isin([0, 1])).any():
            errors.append(f"La columna opcional '{TARGET_COL}' debe contener solo 0 y 1.")
        else:
            y_true = y_series.astype(int).values

    if errors:
        return None, None, errors

    for col in ["estado_civil", "nivel_educacion", "pluralidad"]:
        df[col] = df[col].astype(int)

    return df, y_true, []


def predict_batch(df_valid, bundle):
    X = bundle["preprocessor"].transform(df_valid[FEATURE_COLUMNS]).astype(np.float32)
    if bundle["is_keras"]:
        probs = bundle["model"].predict(X, batch_size=2048, verbose=0).ravel()
    else:
        probs = bundle["model"].predict_proba(X)[:, 1]

    thr = bundle["threshold"]
    preds = (probs >= thr).astype(int)

    out = df_valid.copy()
    out["probabilidad_prematuro"] = np.round(probs.astype(float), 4)
    out["prediccion_binaria"] = preds
    out["etiqueta_experimental"] = np.where(
        preds == 1, "Riesgo elevado (>= umbral)", "Riesgo bajo (< umbral)"
    )
    out["umbral_aplicado"] = thr
    out["modelo_version"] = bundle["version"]
    return out
