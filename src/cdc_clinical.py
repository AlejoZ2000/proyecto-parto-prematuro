"""Contrato, validación estricta e inferencia ligera (.npz) para el modelo clínico internacional CDC-B (16 variables)."""

import json
import os
import joblib
import numpy as np
import pandas as pd

from src.inference import MAX_CSV_ROWS, _parse_strict_number, _predict_mlp_npz
from src.schema import ESTADO_CIVIL_LABELS, NIVEL_EDUCACION_LABELS, PLURALIDAD_LABELS

CDC_RESULTS_PATH = "artifacts/cdc_multiyear/resultados_cdc_multiyear.json"
CDC_PREP_PATH = "artifacts/cdc_multiyear/preprocessor_cdc_16cols.joblib"
CDC_NPZ_PATH = "artifacts/cdc_multiyear/mlp_cdc_16cols_weights.npz"
CDC_KERAS_PATH = "artifacts/cdc_multiyear/mlp_cdc_16cols.keras"
CDC_CURVES_PATH = "artifacts/cdc_multiyear/curvas_cdc_multiyear.png"

CDC_NUMERIC_FEATURES = [
    "edad_madre",
    "embarazos_previos",
    "partos_previos",
    "hijos_vivos_previos",
    "perdidas_previas",
    "rf_cesarn",
    "bmi",
    "cig0_r",
    "ilp_r11",
]

CDC_CATEGORICAL_FEATURES = [
    "estado_civil",
    "nivel_educacion",
    "pluralidad",
    "rf_ppterm",
    "rf_pdiab",
    "rf_phype",
    "rf_inftr",
]

CDC_ALL_FEATURES = CDC_NUMERIC_FEATURES + CDC_CATEGORICAL_FEATURES

YN_UNK_LABELS = {
    0: "No",
    1: "Sí",
    -1: "Desconocido / No aplica",
}

CIG0_LABELS = {
    0: "0: No fumadora antes del embarazo",
    1: "1: 1 a 5 cigarrillos/día",
    2: "2: 6 a 10 cigarrillos/día",
    3: "3: 11 a 20 cigarrillos/día",
}

ILP_R11_LABELS = {
    0: "0: 0 a 3 meses (parto múltiple)",
    1: "1: 4 a 11 meses",
    2: "2: 12 a 17 meses",
    3: "3: 18 a 23 meses",
    4: "4: 24 a 35 meses",
    5: "5: 36 a 47 meses",
    6: "6: 48 a 59 meses",
    7: "7: 60 meses o más",
}

CDC_NUMERIC_CONSTRAINTS = {
    "edad_madre": {"min": 10.0, "max": 56.0, "default": 27.0},
    "embarazos_previos": {"min": 0.0, "max": 20.0, "default": 1.0},
    "partos_previos": {"min": 0.0, "max": 20.0, "default": 1.0},
    "hijos_vivos_previos": {"min": 0.0, "max": 20.0, "default": 1.0},
    "perdidas_previas": {"min": 0.0, "max": 20.0, "default": 0.0},
    "rf_cesarn": {"min": 0.0, "max": 20.0, "default": 0.0},
    "bmi": {"min": 12.0, "max": 70.0, "default": 24.5},
    "cig0_r": {"min": 0.0, "max": 3.0, "default": 0.0},
    "ilp_r11": {"min": 0.0, "max": 10.0, "default": 3.0},
}


def load_cdc_contract(results_path=CDC_RESULTS_PATH):
    if not os.path.exists(results_path):
        return None
    with open(results_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_cdc_artifacts(prefer_lightweight=True):
    contract = load_cdc_contract()
    if contract is None:
        raise FileNotFoundError(f"No existe el contrato CDC en {CDC_RESULTS_PATH}.")
    if not os.path.exists(CDC_PREP_PATH):
        raise FileNotFoundError(f"Preprocesador CDC no encontrado: {CDC_PREP_PATH}")
    prep = joblib.load(CDC_PREP_PATH)
    if prefer_lightweight and os.path.exists(CDC_NPZ_PATH):
        backend = "mlp_npz"
        model = CDC_NPZ_PATH
    elif os.path.exists(CDC_KERAS_PATH):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        model = tf.keras.models.load_model(CDC_KERAS_PATH)
        backend = "keras"
    else:
        raise FileNotFoundError(f"Modelo CDC no encontrado en {CDC_NPZ_PATH} ni {CDC_KERAS_PATH}.")
    thr = float(contract["CDC_B_16cols"]["umbrales"]["mlp"])
    return {
        "contract": contract,
        "preprocessor": prep,
        "model": model,
        "backend": backend,
        "threshold": thr,
        "version": f"CDC-B-16cols ({contract['run_id']})",
    }


def validate_cdc_df(df_raw):
    if df_raw is None or df_raw.empty:
        return None, ["El conjunto de datos está vacío."]
    if len(df_raw) > MAX_CSV_ROWS:
        return None, [f"El archivo tiene {len(df_raw):,} filas y supera el límite de {MAX_CSV_ROWS:,}."]
    missing_cols = [c for c in CDC_ALL_FEATURES if c not in df_raw.columns]
    if missing_cols:
        return None, [f"Faltan columnas requeridas para CDC-B: {', '.join(missing_cols)}"]

    df = pd.DataFrame(index=df_raw.index)
    errors = []

    for col in CDC_NUMERIC_FEATURES:
        bounds = CDC_NUMERIC_CONSTRAINTS[col]
        parsed = []
        for idx, raw_v in enumerate(df_raw[col].tolist(), start=1):
            val, ok = _parse_strict_number(raw_v)
            if not ok:
                errors.append(f"Fila {idx}, columna '{col}': valor '{raw_v}' no es numérico válido.")
                parsed.append(np.nan)
                if len(errors) >= 15:
                    break
            elif not np.isnan(val) and (val < bounds["min"] or val > bounds["max"]):
                errors.append(f"Fila {idx}, columna '{col}': valor {val:g} fuera de rango [{bounds['min']:g}, {bounds['max']:g}].")
                parsed.append(val)
                if len(errors) >= 15:
                    break
            else:
                parsed.append(val)
        df[col] = parsed
        if len(errors) >= 15:
            break

    cat_maps = {
        "estado_civil": set(ESTADO_CIVIL_LABELS.keys()),
        "nivel_educacion": set(NIVEL_EDUCACION_LABELS.keys()),
        "pluralidad": {1, 2, 3},
        "rf_ppterm": set(YN_UNK_LABELS.keys()),
        "rf_pdiab": set(YN_UNK_LABELS.keys()),
        "rf_phype": set(YN_UNK_LABELS.keys()),
        "rf_inftr": set(YN_UNK_LABELS.keys()),
    }
    if len(errors) < 15:
        for col, allowed in cat_maps.items():
            parsed_cat = []
            for idx, raw_v in enumerate(df_raw[col].tolist(), start=1):
                val, ok = _parse_strict_number(raw_v)
                if not ok or np.isnan(val) or not float(val).is_integer() or int(val) not in allowed:
                    errors.append(f"Fila {idx}, columna '{col}': código '{raw_v}' inválido (permitidos: {sorted(allowed)}).")
                    parsed_cat.append(-1)
                    if len(errors) >= 15:
                        break
                else:
                    parsed_cat.append(int(val))
            df[col] = parsed_cat
            if len(errors) >= 15:
                break

    if errors:
        return None, errors
    return df.reset_index(drop=True), []


def predict_cdc_batch(df_valid, bundle):
    X = bundle["preprocessor"].transform(df_valid[CDC_ALL_FEATURES]).astype(np.float32)
    if bundle["backend"] == "mlp_npz":
        probs = _predict_mlp_npz(X, bundle["model"])
    else:
        probs = bundle["model"].predict(X, batch_size=2048, verbose=0).ravel()
    probs = probs.astype(float)
    thr = bundle["threshold"]
    preds = (probs >= thr).astype(int)
    out = df_valid.copy()
    out["puntuacion_experimental"] = np.round(probs, 4)
    out["prediccion_binaria"] = preds
    out["etiqueta_experimental"] = np.where(
        preds == 1, "Por encima del umbral de clasificación", "Por debajo del umbral de clasificación"
    )
    out["umbral_aplicado"] = thr
    out["modelo_version"] = bundle["version"]
    return out, probs


def build_cdc_synthetic_template():
    return pd.DataFrame(
        [
            {
                "edad_madre": 27,
                "embarazos_previos": 1,
                "partos_previos": 1,
                "hijos_vivos_previos": 1,
                "perdidas_previas": 0,
                "rf_cesarn": 0,
                "bmi": 23.5,
                "cig0_r": 0,
                "ilp_r11": 3,
                "estado_civil": 1,
                "nivel_educacion": 3,
                "pluralidad": 1,
                "rf_ppterm": 0,
                "rf_pdiab": 0,
                "rf_phype": 0,
                "rf_inftr": 0,
            },
            {
                "edad_madre": 36,
                "embarazos_previos": 3,
                "partos_previos": 2,
                "hijos_vivos_previos": 2,
                "perdidas_previas": 1,
                "rf_cesarn": 1,
                "bmi": 33.0,
                "cig0_r": 2,
                "ilp_r11": 1,
                "estado_civil": 0,
                "nivel_educacion": 1,
                "pluralidad": 2,
                "rf_ppterm": 1,
                "rf_pdiab": 1,
                "rf_phype": 1,
                "rf_inftr": 0,
            },
        ]
    )
