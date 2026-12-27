"""Módulo de inferencia compartida con validación estricta de CSV y soporte dual (.npz / .keras)."""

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

MAX_CSV_BYTES = 10 * 1024 * 1024
MAX_CSV_ROWS = 50_000


def _apply_platt_calibrator(probs, coef, intercept):
    eps = 1e-6
    p = np.clip(probs, eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p))
    z = np.clip(coef * logits + intercept, -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-z))).ravel()


def _predict_mlp_npz(X, npz_path):
    data = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    h = X.astype(np.float32)
    for layer_info in meta:
        idx = layer_info["idx"]
        if layer_info["type"] == "dense":
            w = data[f"l{idx}_w"]
            b = data[f"l{idx}_b"]
            h = h @ w + b
            act = layer_info["activation"]
            if act == "relu":
                h = np.maximum(0.0, h)
            elif act == "sigmoid":
                h = 1.0 / (1.0 + np.exp(-np.clip(h, -40.0, 40.0)))
        elif layer_info["type"] == "bn":
            gamma = data[f"l{idx}_gamma"]
            beta = data[f"l{idx}_beta"]
            mean = data[f"l{idx}_mean"]
            var = data[f"l{idx}_var"]
            eps = layer_info["epsilon"]
            h = gamma * (h - mean) / np.sqrt(var + eps) + beta
    probs = h.ravel()
    if "cal_coef" in data and "cal_intercept" in data:
        probs = _apply_platt_calibrator(probs, float(data["cal_coef"][0]), float(data["cal_intercept"][0]))
    return probs


def load_results_contract(results_path="artifacts/results/resultados.json"):
    if not os.path.exists(results_path):
        return None
    with open(results_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_artifacts(results_path="artifacts/results/resultados.json", prefer_lightweight=True):
    contract = load_results_contract(results_path)
    if contract is None:
        raise FileNotFoundError("No existe el contrato de resultados en artifacts/results/resultados.json.")

    prep_path = contract.get("artefacto_preprocesador")
    model_path = contract.get("artefacto_modelo")
    npz_path = contract.get("artefacto_pesos_ligeros")

    if not prep_path or not os.path.exists(prep_path):
        raise FileNotFoundError(f"Preprocesador no encontrado: {prep_path}")

    preprocessor = joblib.load(prep_path)

    if prefer_lightweight and npz_path and os.path.exists(npz_path):
        backend = "mlp_npz"
        model = npz_path
    elif model_path and model_path.endswith(".keras") and os.path.exists(model_path):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        backend = "keras"
    elif model_path and os.path.exists(model_path):
        model = joblib.load(model_path)
        backend = "sklearn"
    else:
        raise FileNotFoundError(f"Modelo no encontrado: {model_path}")

    return {
        "contract": contract,
        "preprocessor": preprocessor,
        "model": model,
        "backend": backend,
        "threshold": float(contract["umbral_validacion"]),
        "version": contract.get("modelo_version", "N/A"),
    }


def _parse_strict_number(raw_val):
    """Distingue celda vacía admisible de texto numérico inválido."""
    if pd.isna(raw_val):
        return np.nan, True
    s = str(raw_val).strip()
    if s == "":
        return np.nan, True
    try:
        val = float(s)
        if not np.isfinite(val):
            return None, False
        return val, True
    except ValueError:
        return None, False


def validate_and_prepare_df(df_raw):
    """Valida columnas, tipos estrictos (sin coerción silenciosa), rangos y etiqueta opcional."""
    if df_raw is None or df_raw.empty:
        return None, None, ["El conjunto de datos está vacío."]

    if len(df_raw) > MAX_CSV_ROWS:
        return None, None, [f"El archivo tiene {len(df_raw):,} filas y supera el límite de {MAX_CSV_ROWS:,}."]

    missing_cols = [c for c in FEATURE_COLUMNS if c not in df_raw.columns]
    if missing_cols:
        return None, None, [f"Faltan columnas requeridas: {', '.join(missing_cols)}"]

    df = pd.DataFrame(index=df_raw.index)
    errors = []

    for col in NUMERIC_FEATURES:
        bounds = FEATURE_CONSTRAINTS[col]
        parsed_col = []
        for idx, raw_v in enumerate(df_raw[col].tolist(), start=1):
            val, ok = _parse_strict_number(raw_v)
            if not ok:
                errors.append(f"Fila {idx}, columna '{col}': valor '{raw_v}' no es numérico válido.")
                parsed_col.append(np.nan)
                if len(errors) >= 15:
                    break
            elif not np.isnan(val) and (val < bounds["min"] or val > bounds["max"]):
                errors.append(
                    f"Fila {idx}, columna '{col}': valor {val:g} fuera de rango [{bounds['min']}, {bounds['max']}]."
                )
                parsed_col.append(val)
                if len(errors) >= 15:
                    break
            else:
                parsed_col.append(val)
        df[col] = parsed_col
        if len(errors) >= 15:
            break

    valid_maps = {
        "estado_civil": set(ESTADO_CIVIL_LABELS.keys()),
        "nivel_educacion": set(NIVEL_EDUCACION_LABELS.keys()),
        "pluralidad": set(PLURALIDAD_LABELS.keys()),
    }
    if len(errors) < 15:
        for col, allowed in valid_maps.items():
            parsed_cat = []
            for idx, raw_v in enumerate(df_raw[col].tolist(), start=1):
                val, ok = _parse_strict_number(raw_v)
                if not ok or np.isnan(val) or not float(val).is_integer() or int(val) not in allowed:
                    errors.append(
                        f"Fila {idx}, columna '{col}': código '{raw_v}' inválido (permitidos: {sorted(allowed)})."
                    )
                    parsed_cat.append(-1)
                    if len(errors) >= 15:
                        break
                else:
                    parsed_cat.append(int(val))
            df[col] = parsed_cat
            if len(errors) >= 15:
                break

    y_true = None
    if TARGET_COL in df_raw.columns and len(errors) < 15:
        y_list = []
        for idx, raw_v in enumerate(df_raw[TARGET_COL].tolist(), start=1):
            val, ok = _parse_strict_number(raw_v)
            if not ok or np.isnan(val) or not float(val).is_integer() or int(val) not in (0, 1):
                errors.append(f"Fila {idx}, columna '{TARGET_COL}': valor '{raw_v}' debe ser 0 o 1.")
                if len(errors) >= 15:
                    break
            else:
                y_list.append(int(val))
        if len(y_list) == len(df_raw):
            y_true = np.array(y_list, dtype=int)

    if errors:
        return None, None, errors

    return df.reset_index(drop=True), y_true, []


def predict_batch_raw(df_valid, bundle):
    X = bundle["preprocessor"].transform(df_valid[FEATURE_COLUMNS]).astype(np.float32)
    if bundle["backend"] == "mlp_npz":
        probs = _predict_mlp_npz(X, bundle["model"])
    elif bundle["backend"] == "keras":
        probs = bundle["model"].predict(X, batch_size=2048, verbose=0).ravel()
        cal = bundle["contract"].get("calibracion", {})
        if cal.get("coef") is not None and cal.get("intercept") is not None:
            probs = _apply_platt_calibrator(probs, float(cal["coef"]), float(cal["intercept"]))
    else:
        probs = bundle["model"].predict_proba(X)[:, 1]

    probs = probs.astype(float)
    thr = bundle["threshold"]
    preds = (probs >= thr).astype(int)

    out = df_valid.copy()
    out["probabilidad_prematuro"] = np.round(probs, 4)
    out["prediccion_binaria"] = preds
    out["etiqueta_experimental"] = np.where(
        preds == 1, "Por encima del umbral de clasificación", "Por debajo del umbral de clasificación"
    )
    out["umbral_aplicado"] = thr
    out["modelo_version"] = bundle["version"]
    return out, probs


def predict_batch(df_valid, bundle):
    out, _ = predict_batch_raw(df_valid, bundle)
    return out
