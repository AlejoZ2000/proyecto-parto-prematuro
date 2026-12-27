"""Entrenamiento v3.0.0-dl: MLP sin class_weight (fiel a Wong et al. 2022 en ese punto) vs MLP con class_weight + calibración Platt."""

import json
import os
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
    roc_curve,
    precision_recall_curve,
)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

from src.schema import (  # noqa: E402
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    DERIVED_NUMERIC,
    ObstetricFeatureEngineer,
    TARGET_COL,
    POSITIVE_LABEL,
    POSITIVE_NAME,
    NEGATIVE_NAME,
)

RANDOM_SEED = 42
MODEL_VERSION = "3.0.0-dl"


def set_seeds(seed=RANDOM_SEED):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_preprocessor():
    all_num = NUMERIC_FEATURES + DERIVED_NUMERIC
    ct = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                all_num,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("feat_eng", ObstetricFeatureEngineer()), ("ct", ct)])


def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def compute_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    spec = tn / (tn + fp) if (tn + fp) > 0 else None
    prev = float(np.mean(y_true))
    brier_ref = prev * (1.0 - prev)
    return {
        "n": int(len(y_true)),
        "prevalencia": prev,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "especificidad": float(spec) if spec is not None else None,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "brier_referencia_prevalencia": float(brier_ref),
        "ece_10_bins": compute_ece(y_true, y_prob, n_bins=10),
        "matriz_confusion": [[tn, fp], [fn, tp]],
    }


def select_threshold_val(y_val, y_prob_val):
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.08, 0.70, 63):
        y_pred = (y_prob_val >= thr).astype(int)
        score = f1_score(y_val, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(round(thr, 3))
    return best_thr, float(best_f1)


def build_mlp(input_dim, lr=8e-4):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.30),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="roc_auc"),
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    return model


def fit_platt_calibrator(probs_cal, y_cal):
    eps = 1e-6
    p = np.clip(probs_cal, eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    lr.fit(logits, y_cal)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def apply_platt_calibrator(probs, coef, intercept):
    eps = 1e-6
    p = np.clip(probs, eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p))
    z = np.clip(coef * logits + intercept, -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-z))).ravel()


def export_mlp_weights_npz(keras_model, npz_path, cal_coef=None, cal_intercept=None):
    meta = []
    arrays = {}
    idx = 0
    for layer in keras_model.layers:
        if isinstance(layer, tf.keras.layers.Dense):
            w, b = layer.get_weights()
            arrays[f"l{idx}_w"] = w.astype(np.float32)
            arrays[f"l{idx}_b"] = b.astype(np.float32)
            meta.append({"type": "dense", "idx": idx, "activation": layer.activation.__name__})
            idx += 1
        elif isinstance(layer, tf.keras.layers.BatchNormalization):
            gamma, beta, mean, var = layer.get_weights()
            arrays[f"l{idx}_gamma"] = gamma.astype(np.float32)
            arrays[f"l{idx}_beta"] = beta.astype(np.float32)
            arrays[f"l{idx}_mean"] = mean.astype(np.float32)
            arrays[f"l{idx}_var"] = var.astype(np.float32)
            meta.append({"type": "bn", "idx": idx, "epsilon": float(layer.epsilon)})
            idx += 1
    if cal_coef is not None and cal_intercept is not None:
        arrays["cal_coef"] = np.array([cal_coef], dtype=np.float64)
        arrays["cal_intercept"] = np.array([cal_intercept], dtype=np.float64)
    arrays["meta_json"] = np.array(json.dumps(meta))
    np.savez(npz_path, **arrays)


def predict_mlp_npz(X, npz_path):
    data = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    h = X.astype(np.float32)
    for layer_info in meta:
        idx = layer_info["idx"]
        if layer_info["type"] == "dense":
            h = h @ data[f"l{idx}_w"] + data[f"l{idx}_b"]
            act = layer_info["activation"]
            if act == "relu":
                h = np.maximum(0.0, h)
            elif act == "sigmoid":
                h = 1.0 / (1.0 + np.exp(-np.clip(h, -40.0, 40.0)))
        elif layer_info["type"] == "bn":
            h = (
                data[f"l{idx}_gamma"]
                * (h - data[f"l{idx}_mean"])
                / np.sqrt(data[f"l{idx}_var"] + layer_info["epsilon"])
                + data[f"l{idx}_beta"]
            )
    probs = h.ravel()
    if "cal_coef" in data and "cal_intercept" in data:
        probs = apply_platt_calibrator(probs, float(data["cal_coef"][0]), float(data["cal_intercept"][0]))
    return probs


def save_plots(history_dict, y_test, prob_test, prob_raw_test, model_label, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    epochs = range(1, len(history_dict["loss"]) + 1)

    axes[0].plot(epochs, history_dict["loss"], marker="o", label="Entrenamiento")
    axes[0].plot(epochs, history_dict["val_loss"], marker="s", label="Validación (mes 9)")
    axes[0].set_title(f"Pérdida (Binary Crossentropy) - {model_label}")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Pérdida")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_dict["accuracy"], marker="o", label="Entrenamiento")
    axes[1].plot(epochs, history_dict["val_accuracy"], marker="s", label="Validación (mes 9)")
    axes[1].set_title(f"Accuracy - {model_label}")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    curvas_path = os.path.join(out_dir, "curvas_entrenamiento_mlp.png")
    fig.savefig(curvas_path, dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    fpr, tpr, _ = roc_curve(y_test, prob_test)
    roc_auc = roc_auc_score(y_test, prob_test)
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title(f"Curva ROC (Prueba interna) - {model_label}")
    axes[0].set_xlabel("Tasa de Falsos Positivos")
    axes[0].set_ylabel("Sensibilidad (Recall)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    prec, rec, _ = precision_recall_curve(y_test, prob_test)
    pr_auc = average_precision_score(y_test, prob_test)
    axes[1].plot(rec, prec, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].axhline(y=float(np.mean(y_test)), color="k", linestyle="--", alpha=0.5, label="Prevalencia base")
    axes[1].set_title(f"Curva Precision-Recall (Prueba) - {model_label}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    frac_pos, mean_pred = calibration_curve(y_test, prob_test, n_bins=10, strategy="quantile")
    axes[2].plot(mean_pred, frac_pos, marker="o", label=f"Calibrado (Brier={brier_score_loss(y_test, prob_test):.4f})")
    if prob_raw_test is not None:
        frac_r, mean_r = calibration_curve(y_test, prob_raw_test, n_bins=10, strategy="quantile")
        axes[2].plot(mean_r, frac_r, marker="x", linestyle="--", label=f"Sin calibrar (Brier={brier_score_loss(y_test, prob_raw_test):.4f})")
    axes[2].plot([0, 1], [0, 1], "k:", alpha=0.6, label="Calibración perfecta")
    axes[2].set_title("Curva de calibración (Prueba interna)")
    axes[2].set_xlabel("Probabilidad predicha media")
    axes[2].set_ylabel("Frecuencia real prematuro")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    eval_path = os.path.join(out_dir, "curvas_roc_pr_test.png")
    fig.savefig(eval_path, dpi=140)
    plt.close(fig)

    return curvas_path, eval_path


def run_training(data_path="data/processed/natalidad_armonizada.csv.gz"):
    set_seeds()
    os.makedirs("artifacts/model", exist_ok=True)
    os.makedirs("artifacts/results", exist_ok=True)

    df = pd.read_csv(data_path)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val_cal = df[(df["split"] == "val") & (df["mes_nacimiento"] == 9)].reset_index(drop=True)
    df_val_sel = df[(df["split"] == "val") & (df["mes_nacimiento"] == 10)].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    X_train_raw, y_train = df_train[FEATURE_COLUMNS], df_train[TARGET_COL].values
    X_cal_raw, y_cal = df_val_cal[FEATURE_COLUMNS], df_val_cal[TARGET_COL].values
    X_val_raw, y_val = df_val_sel[FEATURE_COLUMNS], df_val_sel[TARGET_COL].values
    X_test_raw, y_test = df_test[FEATURE_COLUMNS], df_test[TARGET_COL].values

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw).astype(np.float32)
    X_cal = preprocessor.transform(X_cal_raw).astype(np.float32)
    X_val = preprocessor.transform(X_val_raw).astype(np.float32)
    X_test = preprocessor.transform(X_test_raw).astype(np.float32)

    prep_path = "artifacts/model/preprocessor.joblib"
    joblib.dump(preprocessor, prep_path)

    print("Entrenando Regresión Logística (referencia lineal)...")
    lr = LogisticRegression(max_iter=500, random_state=RANDOM_SEED)
    lr.fit(X_train, y_train)
    lr_val_prob = lr.predict_proba(X_val)[:, 1]
    lr_thr, lr_f1 = select_threshold_val(y_val, lr_val_prob)

    print("Entrenando HistGradientBoostingClassifier (referencia árboles)...")
    hgb = HistGradientBoostingClassifier(
        max_iter=150, max_depth=6, learning_rate=0.08, random_state=RANDOM_SEED
    )
    hgb.fit(X_train, y_train)
    hgb_val_prob = hgb.predict_proba(X_val)[:, 1]
    hgb_thr, hgb_f1 = select_threshold_val(y_val, hgb_val_prob)

    # MLP 1: Sin class_weight (fiel a la implementación MLP de Wong et al. 2022 en ese punto)
    print("Entrenando MLP sin class_weight (128-64-32)...")
    mlp_nocw = build_mlp(X_train.shape[1], lr=8e-4)
    es_nocw = tf.keras.callbacks.EarlyStopping(
        monitor="val_pr_auc", mode="max", patience=4, restore_best_weights=True
    )
    hist_nocw = mlp_nocw.fit(
        X_train,
        y_train,
        validation_data=(X_cal, y_cal),
        epochs=20,
        batch_size=1024,
        callbacks=[es_nocw],
        verbose=2,
    )
    nocw_val_prob = mlp_nocw.predict(X_val, batch_size=2048, verbose=0).ravel()
    nocw_thr, nocw_f1 = select_threshold_val(y_val, nocw_val_prob)

    # MLP 2: Con class_weight (adaptación del proyecto) + calibración Platt en mes 9 (X_cal)
    cw_vals = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y_train)
    cw_dict = {0: float(cw_vals[0]), 1: float(cw_vals[1])}
    print("Entrenando MLP con class_weight + calibración Platt (128-64-32):", cw_dict)
    mlp_cw = build_mlp(X_train.shape[1], lr=8e-4)
    es_cw = tf.keras.callbacks.EarlyStopping(
        monitor="val_pr_auc", mode="max", patience=4, restore_best_weights=True
    )
    hist_cw = mlp_cw.fit(
        X_train,
        y_train,
        validation_data=(X_cal, y_cal),
        epochs=20,
        batch_size=1024,
        class_weight=cw_dict,
        callbacks=[es_cw],
        verbose=2,
    )
    cw_cal_raw = mlp_cw.predict(X_cal, batch_size=2048, verbose=0).ravel()
    cal_coef, cal_intercept = fit_platt_calibrator(cw_cal_raw, y_cal)
    cw_val_raw = mlp_cw.predict(X_val, batch_size=2048, verbose=0).ravel()
    cw_val_cal = apply_platt_calibrator(cw_val_raw, cal_coef, cal_intercept)
    cw_thr, cw_f1 = select_threshold_val(y_val, cw_val_cal)

    comparacion_val = {
        "logistic_regression_ref": {
            "roc_auc": float(roc_auc_score(y_val, lr_val_prob)),
            "pr_auc": float(average_precision_score(y_val, lr_val_prob)),
            "f1_opt_val": lr_f1,
            "umbral_val": lr_thr,
            "brier_val": float(brier_score_loss(y_val, lr_val_prob)),
            "accuracy_05": float(accuracy_score(y_val, (lr_val_prob >= 0.5).astype(int))),
        },
        "hist_gradient_boosting_ref": {
            "roc_auc": float(roc_auc_score(y_val, hgb_val_prob)),
            "pr_auc": float(average_precision_score(y_val, hgb_val_prob)),
            "f1_opt_val": hgb_f1,
            "umbral_val": hgb_thr,
            "brier_val": float(brier_score_loss(y_val, hgb_val_prob)),
            "accuracy_05": float(accuracy_score(y_val, (hgb_val_prob >= 0.5).astype(int))),
        },
        "mlp_128_64_32_sin_cw": {
            "roc_auc": float(roc_auc_score(y_val, nocw_val_prob)),
            "pr_auc": float(average_precision_score(y_val, nocw_val_prob)),
            "f1_opt_val": nocw_f1,
            "umbral_val": nocw_thr,
            "brier_val": float(brier_score_loss(y_val, nocw_val_prob)),
            "accuracy_05": float(accuracy_score(y_val, (nocw_val_prob >= 0.5).astype(int))),
        },
        "mlp_128_64_32_cw_calibrada": {
            "roc_auc": float(roc_auc_score(y_val, cw_val_cal)),
            "pr_auc": float(average_precision_score(y_val, cw_val_cal)),
            "f1_opt_val": cw_f1,
            "umbral_val": cw_thr,
            "brier_val": float(brier_score_loss(y_val, cw_val_cal)),
            "brier_val_sin_calibrar": float(brier_score_loss(y_val, cw_val_raw)),
            "accuracy_05": float(accuracy_score(y_val, (cw_val_cal >= 0.5).astype(int))),
        },
    }
    print("Comparación en validación (mes 10):", json.dumps(comparacion_val, indent=2))

    # Seleccionar la mejor MLP en validación combinando PR-AUC y calibración (menor Brier si empatan en PR-AUC)
    dl_candidates = ["mlp_128_64_32_sin_cw", "mlp_128_64_32_cw_calibrada"]
    selected_name = max(
        dl_candidates,
        key=lambda k: (round(comparacion_val[k]["pr_auc"], 4), -comparacion_val[k]["brier_val"]),
    )

    if selected_name == "mlp_128_64_32_cw_calibrada":
        selected_model = mlp_cw
        selected_history = hist_cw
        selected_thr = cw_thr
        used_cal = (cal_coef, cal_intercept)
        prob_train = apply_platt_calibrator(mlp_cw.predict(X_train, batch_size=2048, verbose=0).ravel(), cal_coef, cal_intercept)
        prob_cal_set = apply_platt_calibrator(cw_cal_raw, cal_coef, cal_intercept)
        prob_val = cw_val_cal
        prob_raw_test = mlp_cw.predict(X_test, batch_size=2048, verbose=0).ravel()
        prob_test = apply_platt_calibrator(prob_raw_test, cal_coef, cal_intercept)
    else:
        selected_model = mlp_nocw
        selected_history = hist_nocw
        selected_thr = nocw_thr
        used_cal = (None, None)
        prob_train = mlp_nocw.predict(X_train, batch_size=2048, verbose=0).ravel()
        prob_cal_set = mlp_nocw.predict(X_cal, batch_size=2048, verbose=0).ravel()
        prob_val = nocw_val_prob
        prob_raw_test = None
        prob_test = mlp_nocw.predict(X_test, batch_size=2048, verbose=0).ravel()

    mlp_path = "artifacts/model/mlp_prematuro.keras"
    npz_path = "artifacts/model/mlp_weights.npz"
    selected_model.save(mlp_path)
    export_mlp_weights_npz(selected_model, npz_path, cal_coef=used_cal[0], cal_intercept=used_cal[1])
    joblib.dump(hgb, "artifacts/model/hgb_baseline.joblib")
    joblib.dump(lr, "artifacts/model/lr_baseline.joblib")

    sample_X = X_test[:200]
    prob_npz = predict_mlp_npz(sample_X, npz_path)
    max_diff_npz = float(np.max(np.abs(prob_test[:200] - prob_npz)))
    assert max_diff_npz < 1e-5, f"Diferencia .npz: {max_diff_npz}"
    print(f"Serialización y calibración verificadas: diff .npz={max_diff_npz:.2e}")

    mask_br = (df_test["pais"] == "BR").values
    mask_us = (df_test["pais"] == "US").values

    history_clean = {k: [float(v) for v in vals] for k, vals in selected_history.history.items()}
    curvas_path, eval_path = save_plots(
        history_clean, y_test, prob_test, prob_raw_test, selected_name, "artifacts/results"
    )

    resultados = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "fecha": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "modelo_seleccionado": selected_name,
        "modelo_tipo": "Deep Learning (MLP Keras + calibración Platt)" if used_cal[0] is not None else "Deep Learning (MLP Keras)",
        "referencia_cientifica": (
            "Adaptacion inspirada en Wong et al. (2022), Sci Rep, doi:10.1038/s41598-022-23782-w. "
            "Nota: la MLP original de Wong et al. no uso class_weight; cualquier ponderacion y calibracion Platt es adaptacion propia."
        ),
        "modelo_version": MODEL_VERSION,
        "artefacto_modelo": mlp_path,
        "artefacto_pesos_ligeros": npz_path,
        "artefacto_preprocesador": prep_path,
        "calibracion": {
            "metodo": "Platt scaling (Regresion Logistica sobre logits en mes 9)" if used_cal[0] is not None else "Sin calibrador externo (BCE natural)",
            "coef": used_cal[0],
            "intercept": used_cal[1],
        },
        "fuentes": ["SINASC Brasil 2024", "CDC/NCHS EE. UU. 2024"],
        "prueba_ecuador_externa": None,
        "clase_positiva": {"valor": POSITIVE_LABEL, "nombre": POSITIVE_NAME},
        "clase_negativa": {"valor": 0, "nombre": NEGATIVE_NAME},
        "matriz_orientacion": "Filas=Real [0: A termino, 1: Prematuro], Columnas=Predicho [0: A termino, 1: Prematuro]; [[TN, FP], [FN, TP]]",
        "criterio_umbral": "Maximo F1 en validacion (mes 10)",
        "umbral_validacion": selected_thr,
        "particion": "temporal_estricta por mes de nacimiento (mes 1-8 train, mes 9 calibracion, mes 10 seleccion/umbral, mes 11-12 test)",
        "comparacion_validacion": comparacion_val,
        "metricas": {
            "train": compute_metrics(y_train, prob_train, selected_thr),
            "val_cal": compute_metrics(y_cal, prob_cal_set, selected_thr),
            "val": compute_metrics(y_val, prob_val, selected_thr),
            "test": compute_metrics(y_test, prob_test, selected_thr),
            "test_BR": compute_metrics(y_test[mask_br], prob_test[mask_br], selected_thr),
            "test_US": compute_metrics(y_test[mask_us], prob_test[mask_us], selected_thr),
            "ecuador_externa": None,
        },
        "historia_mlp": history_clean,
        "graficas": {
            "curvas_entrenamiento": curvas_path.replace("\\", "/"),
            "curvas_roc_pr_test": eval_path.replace("\\", "/"),
        },
        "serializacion_verificada": True,
        "equivalencia_npz_max_diff": max_diff_npz,
    }

    with open("artifacts/results/resultados.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    print("Resultados v3 guardados en artifacts/results/resultados.json")


if __name__ == "__main__":
    run_training()
