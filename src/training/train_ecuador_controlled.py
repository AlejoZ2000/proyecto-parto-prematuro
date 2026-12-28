"""Ejecución controlada del modelo ecuatoriano A_ec_23_24 con filtrado estricto por anio_nac y artefactos independientes."""

import json
import os
import platform
import sys
import zipfile
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

from src.inference import _predict_mlp_npz, load_artifacts, predict_batch_raw  # noqa: E402
from src.schema import (  # noqa: E402
    CATEGORICAL_FEATURES,
    DERIVED_NUMERIC,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COL,
    POSITIVE_LABEL,
    POSITIVE_NAME,
    NEGATIVE_NAME,
)
from src.training.train_and_eval import (  # noqa: E402
    build_mlp,
    build_preprocessor,
    compute_metrics,
    export_mlp_weights_npz,
    select_threshold_val,
)
from src.training.run_lines_ab import _parse_inec_df, select_threshold_for_recall  # noqa: E402

RANDOM_SEED = 42
MODEL_VERSION = "4.0.0-ec-ctrl"
OUT_DIR = "artifacts/ecuador_a_ec_23_24"
FORBIDDEN_COLS = {"sem_gest", "peso", "talla", "apgar1", "apgar5", "tipo_part", "con_pren"}


def _load_inec_year_filtered(path_or_zip, year_str, csv_inner=None, is_2025=False):
    if csv_inner:
        with zipfile.ZipFile(path_or_zip) as z:
            with z.open(csv_inner) as f:
                raw = pd.read_csv(f, sep=";", dtype=str, low_memory=False)
    else:
        raw = pd.read_csv(path_or_zip, sep=";", dtype=str, low_memory=False)

    n_bruto = len(raw)
    mask_yr = raw["anio_nac"].str.strip() == year_str
    n_excl_anio = int((~mask_yr).sum())
    raw_yr = raw.loc[mask_yr].copy()
    del raw

    sem = pd.to_numeric(raw_yr["sem_gest"], errors="coerce")
    mask_sem = (sem >= 22) & (sem <= 42)
    n_excl_sem = int((~mask_sem).sum())

    df = _parse_inec_df(raw_yr, is_2025=is_2025)
    del raw_yr

    stats = {
        "anio": year_str,
        "total_bruto": int(n_bruto),
        "excluidos_anio_nac": n_excl_anio,
        "con_anio_nac_valido": int(n_bruto - n_excl_anio),
        "excluidos_sem_gest": n_excl_sem,
        "validos_finales": int(len(df)),
        "prematuros": int(df[TARGET_COL].sum()),
        "no_prematuros": int(len(df) - df[TARGET_COL].sum()),
        "prevalencia": float(df[TARGET_COL].mean()),
    }
    return df, stats


def _save_ec_plots(history_dict, y_25, prob_ec25, prob_v3_25, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ep = range(1, len(history_dict["loss"]) + 1)

    axes[0].plot(ep, history_dict["loss"], marker="o", label="Entrenamiento (2023+2024 m1-8)")
    axes[0].plot(ep, history_dict["val_loss"], marker="s", label="Validación (2024 m9)")
    axes[0].set_title("Pérdida (Binary Crossentropy) - MLP Ecuatoriana")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Pérdida")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep, history_dict["accuracy"], marker="o", label="Entrenamiento")
    axes[1].plot(ep, history_dict["val_accuracy"], marker="s", label="Validación (2024 m9)")
    axes[1].set_title("Accuracy - MLP Ecuatoriana")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    p_curvas = os.path.join(out_dir, "curvas_entrenamiento_ec.png")
    fig.savefig(p_curvas, dpi=140)
    plt.close(fig)

    from sklearn.calibration import calibration_curve
    from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score, brier_score_loss

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    fpr_e, tpr_e, _ = roc_curve(y_25, prob_ec25)
    fpr_v, tpr_v, _ = roc_curve(y_25, prob_v3_25)
    axes[0].plot(fpr_e, tpr_e, label=f"A_ec_23_24 (AUC={roc_auc_score(y_25, prob_ec25):.4f})")
    axes[0].plot(fpr_v, tpr_v, linestyle="--", label=f"v3.0.0-dl (AUC={roc_auc_score(y_25, prob_v3_25):.4f})")
    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.5)
    axes[0].set_title("ROC en Ecuador 2025 (anio_nac=2025)")
    axes[0].set_xlabel("Tasa de Falsos Positivos")
    axes[0].set_ylabel("Recall")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    pe, re_, _ = precision_recall_curve(y_25, prob_ec25)
    pv, rv, _ = precision_recall_curve(y_25, prob_v3_25)
    axes[1].plot(re_, pe, label=f"A_ec_23_24 (PR-AUC={average_precision_score(y_25, prob_ec25):.4f})")
    axes[1].plot(rv, pv, linestyle="--", label=f"v3.0.0-dl (PR-AUC={average_precision_score(y_25, prob_v3_25):.4f})")
    axes[1].axhline(y=float(np.mean(y_25)), color="k", linestyle=":", alpha=0.5, label="Prevalencia")
    axes[1].set_title("Precision-Recall en Ecuador 2025")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fe, me = calibration_curve(y_25, prob_ec25, n_bins=10, strategy="quantile")
    fv, mv = calibration_curve(y_25, prob_v3_25, n_bins=10, strategy="quantile")
    axes[2].plot(me, fe, marker="o", label=f"A_ec_23_24 (Brier={brier_score_loss(y_25, prob_ec25):.4f})")
    axes[2].plot(mv, fv, marker="x", linestyle="--", label=f"v3.0.0-dl (Brier={brier_score_loss(y_25, prob_v3_25):.4f})")
    axes[2].plot([0, 1], [0, 1], "k:", alpha=0.6, label="Perfecta")
    axes[2].set_title("Calibración en Ecuador 2025")
    axes[2].set_xlabel("Probabilidad predicha")
    axes[2].set_ylabel("Frecuencia real")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    p_eval = os.path.join(out_dir, "curvas_eval_ec25.png")
    fig.savefig(p_eval, dpi=140)
    plt.close(fig)
    return p_curvas.replace("\\", "/"), p_eval.replace("\\", "/")


def run_controlled():
    assert not (set(FEATURE_COLUMNS) & FORBIDDEN_COLS), "Columnas prohibidas detectadas en FEATURE_COLUMNS"
    os.makedirs(OUT_DIR, exist_ok=True)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    # 1. Preparar datos 2023 y 2024 filtrados estrictamente por anio_nac
    ec23, stats23 = _load_inec_year_filtered("data/raw/inec/inec_nacidosvivos_2023.csv", "2023", is_2025=False)
    ec24, stats24 = _load_inec_year_filtered(
        "data/raw/inec/DATOS_ABIERTOS_ENV_2024.zip", "2024", csv_inner="DATOS ABIERTOS ENV 2024_/ENV_2024.csv", is_2025=False
    )

    ec_tr = pd.concat([ec23, ec24[ec24["mes_nacimiento"] <= 8]], ignore_index=True)
    ec_es = ec24[ec24["mes_nacimiento"] == 9].reset_index(drop=True)
    ec_val = ec24[ec24["mes_nacimiento"] == 10].reset_index(drop=True)
    ec_24_rest = ec24[ec24["mes_nacimiento"] >= 11].reset_index(drop=True)

    y_tr = ec_tr[TARGET_COL].values
    y_es = ec_es[TARGET_COL].values
    y_val = ec_val[TARGET_COL].values

    # 2. Preprocesamiento ajustado SOLO en entrenamiento
    prep = build_preprocessor()
    X_tr = prep.fit_transform(ec_tr[FEATURE_COLUMNS]).astype(np.float32)
    X_es = prep.transform(ec_es[FEATURE_COLUMNS]).astype(np.float32)
    X_val = prep.transform(ec_val[FEATURE_COLUMNS]).astype(np.float32)

    # 3. Entrenamiento MLP ecuatoriana (misma configuracion base A_ec_23_24)
    model = build_mlp(X_tr.shape[1], lr=8e-4)
    es_cb = tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=4, restore_best_weights=True)
    history = model.fit(
        X_tr,
        y_tr,
        validation_data=(X_es, y_es),
        epochs=20,
        batch_size=1024,
        callbacks=[es_cb],
        verbose=2,
    )

    prob_tr = model.predict(X_tr, batch_size=2048, verbose=0).ravel()
    prob_es = model.predict(X_es, batch_size=2048, verbose=0).ravel()
    prob_val = model.predict(X_val, batch_size=2048, verbose=0).ravel()

    # 4. Seleccion de umbrales UNICAMENTE en validacion (2024 mes 10)
    thr_f1, _ = select_threshold_val(y_val, prob_val)
    thr_r25 = select_threshold_for_recall(y_val, prob_val, target_recall=0.25)

    # 5. Guardar artefactos ANTES de evaluar 2025
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    keras_path = os.path.join(OUT_DIR, "mlp_ec_23_24.keras").replace("\\", "/")
    npz_path = os.path.join(OUT_DIR, "mlp_ec_23_24_weights.npz").replace("\\", "/")
    prep_path = os.path.join(OUT_DIR, "preprocessor_ec_23_24.joblib").replace("\\", "/")
    schema_path = os.path.join(OUT_DIR, "schema_ec_23_24.json").replace("\\", "/")

    model.save(keras_path)
    export_mlp_weights_npz(model, npz_path)
    joblib.dump(prep, prep_path)

    schema_info = {
        "run_id": run_id,
        "modelo_version": MODEL_VERSION,
        "feature_columns_orden": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "derived_numeric": DERIVED_NUMERIC,
        "target_col": TARGET_COL,
        "umbrales_validacion_2024_m10": {
            "umbral_f1": thr_f1,
            "umbral_sensibilidad_25": thr_r25,
            "criterio_f1": "Maximo F1 en Ecuador 2024 mes 10",
            "criterio_r25": "Maximo F1 con recall >= 0.25 en Ecuador 2024 mes 10",
        },
        "configuracion": {
            "semilla": RANDOM_SEED,
            "arquitectura": "Dense(128,relu)-BN-Drop(0.30)-Dense(64,relu)-BN-Drop(0.25)-Dense(32,relu)-Drop(0.15)-Dense(1,sigmoid)",
            "optimizer": "Adam(lr=8e-4)",
            "loss": "binary_crossentropy",
            "class_weight": None,
            "early_stopping": "monitor=val_pr_auc, mode=max, patience=4, restore_best_weights=True",
            "batch_size": 1024,
            "epochs_max": 20,
        },
        "entorno": {
            "python": sys.version.split()[0],
            "sistema": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "tensorflow": tf.__version__,
        },
    }
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(schema_info, f, ensure_ascii=False, indent=2)

    # Verificar equivalencia de artefactos guardados con datos sintéticos ANTES de 2025
    syn_df = pd.DataFrame(
        [
            {"edad_madre": 24, "embarazos_previos": 0, "partos_previos": 0, "hijos_vivos_previos": 0, "perdidas_previas": 0, "estado_civil": 1, "nivel_educacion": 2, "pluralidad": 1},
            {"edad_madre": 39, "embarazos_previos": 3, "partos_previos": 1, "hijos_vivos_previos": 1, "perdidas_previas": 2, "estado_civil": 0, "nivel_educacion": 1, "pluralidad": 2},
        ]
    )
    prep_loaded = joblib.load(prep_path)
    keras_loaded = tf.keras.models.load_model(keras_path)
    X_syn = prep_loaded.transform(syn_df[FEATURE_COLUMNS]).astype(np.float32)
    p_syn_mem = model.predict(X_syn, verbose=0).ravel()
    p_syn_ker = keras_loaded.predict(X_syn, verbose=0).ravel()
    p_syn_npz = _predict_mlp_npz(X_syn, npz_path)
    diff_ker = float(np.max(np.abs(p_syn_mem - p_syn_ker)))
    diff_npz = float(np.max(np.abs(p_syn_mem - p_syn_npz)))
    assert diff_ker < 1e-5 and diff_npz < 1e-5, f"Error equivalencia: ker={diff_ker}, npz={diff_npz}"
    print(f"Artefactos guardados en {OUT_DIR} y verificados (diff_ker={diff_ker:.2e}, diff_npz={diff_npz:.2e}).")

    # 6. Evaluacion adicional exploratoria sobre nacimientos ocurridos en 2025 (anio_nac == 2025)
    ec25, stats25 = _load_inec_year_filtered(
        "data/raw/inec/Datos_abiertos_ENV_EDF_2025.zip", "2025", csv_inner="env_2025/ENV_2025.csv", is_2025=True
    )
    X_25 = prep_loaded.transform(ec25[FEATURE_COLUMNS]).astype(np.float32)
    y_25 = ec25[TARGET_COL].values
    prob_ec25 = _predict_mlp_npz(X_25, npz_path)

    # Evaluar v3.0.0-dl sobre exactamente el mismo subconjunto 2025
    bundle_v3 = load_artifacts()
    _, prob_v3_25 = predict_batch_raw(ec25[FEATURE_COLUMNS], bundle_v3)
    thr_v3 = bundle_v3["threshold"]

    history_clean = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    p_curvas, p_eval = _save_ec_plots(history_clean, y_25, prob_ec25, prob_v3_25, OUT_DIR)

    resultados = {
        "run_id": run_id,
        "fecha": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "modelo": "A_ec_23_24_controlado",
        "modelo_version": MODEL_VERSION,
        "nota_metodologica": (
            "Nueva ejecucion controlada entrenada solo con registros cuyo anio_nac coincide con 2023 y 2024. "
            "Evaluacion en anio_nac=2025 es adicional exploratoria; no existen IDs maternos para descartar madres repetidas entre anios."
        ),
        "datos_por_anio": {"ec_2023": stats23, "ec_2024": stats24, "ec_2025_subconjunto": stats25},
        "particiones_desarrollo": {
            "train_ec23_plus_ec24_m1_8": int(len(ec_tr)),
            "early_stop_ec24_m9": int(len(ec_es)),
            "validacion_umbrales_ec24_m10": int(len(ec_val)),
            "ec24_m11_12_no_usado_en_train": int(len(ec_24_rest)),
        },
        "umbrales": {"umbral_f1": thr_f1, "umbral_r25": thr_r25},
        "metricas_desarrollo": {
            "train_thr_r25": compute_metrics(y_tr, prob_tr, thr_r25),
            "train_thr_f1": compute_metrics(y_tr, prob_tr, thr_f1),
            "early_stop_m9_thr_r25": compute_metrics(y_es, prob_es, thr_r25),
            "val_m10_thr_r25": compute_metrics(y_val, prob_val, thr_r25),
            "val_m10_thr_f1": compute_metrics(y_val, prob_val, thr_f1),
        },
        "evaluacion_adicional_ec25": {
            "A_ec_23_24_thr_r25": compute_metrics(y_25, prob_ec25, thr_r25),
            "A_ec_23_24_thr_f1": compute_metrics(y_25, prob_ec25, thr_f1),
            "v3_0_0_dl_thr_015": compute_metrics(y_25, prob_v3_25, thr_v3),
        },
        "verificacion_equivalencia": {
            "diff_keras_vs_mem": diff_ker,
            "diff_npz_vs_mem": diff_npz,
            "sinteticos_probs_npz": [float(x) for x in p_syn_npz],
        },
        "historia_mlp": history_clean,
        "graficas": {"curvas_entrenamiento": p_curvas, "curvas_eval_ec25": p_eval},
        "artefactos": {
            "keras": keras_path,
            "npz": npz_path,
            "preprocessor": prep_path,
            "schema": schema_path,
        },
    }

    res_path = os.path.join(OUT_DIR, "resultados_ec_23_24.json").replace("\\", "/")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    print("Resultados guardados en:", res_path)


if __name__ == "__main__":
    run_controlled()
