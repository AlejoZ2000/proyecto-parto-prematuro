"""Entrenamiento reproducible con selección de modelo Deep Learning MLP, baselines comparativos y exportación dual (.keras + .npz)."""

import json
import os
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    TARGET_COL,
    POSITIVE_LABEL,
    POSITIVE_NAME,
    NEGATIVE_NAME,
)

RANDOM_SEED = 42
MODEL_VERSION = "2.0.0-dl"


def set_seeds(seed=RANDOM_SEED):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_preprocessor():
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def compute_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    spec = tn / (tn + fp) if (tn + fp) > 0 else None
    return {
        "n": int(len(y_true)),
        "prevalencia": float(np.mean(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "especificidad": float(spec) if spec is not None else None,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "matriz_confusion": [[tn, fp], [fn, tp]],
    }


def select_threshold_val(y_val, y_prob_val):
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.10, 0.85, 76):
        y_pred = (y_prob_val >= thr).astype(int)
        score = f1_score(y_val, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(round(thr, 3))
    return best_thr, float(best_f1)


def build_mlp_base(input_dim):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.20),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="roc_auc"),
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    return model


def build_mlp_wong(input_dim):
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
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="roc_auc"),
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    return model


def export_mlp_weights_npz(keras_model, npz_path):
    """Exporta capas Dense y BatchNormalization en orden para inferencia NumPy exacta sin TensorFlow."""
    meta = []
    arrays = {}
    idx = 0
    for layer in keras_model.layers:
        if isinstance(layer, tf.keras.layers.Dense):
            w, b = layer.get_weights()
            act = layer.activation.__name__
            arrays[f"l{idx}_w"] = w.astype(np.float32)
            arrays[f"l{idx}_b"] = b.astype(np.float32)
            meta.append({"type": "dense", "idx": idx, "activation": act})
            idx += 1
        elif isinstance(layer, tf.keras.layers.BatchNormalization):
            gamma, beta, mean, var = layer.get_weights()
            arrays[f"l{idx}_gamma"] = gamma.astype(np.float32)
            arrays[f"l{idx}_beta"] = beta.astype(np.float32)
            arrays[f"l{idx}_mean"] = mean.astype(np.float32)
            arrays[f"l{idx}_var"] = var.astype(np.float32)
            meta.append({"type": "bn", "idx": idx, "epsilon": float(layer.epsilon)})
            idx += 1
    arrays["meta_json"] = np.array(json.dumps(meta))
    np.savez(npz_path, **arrays)


def predict_mlp_npz(X, npz_path):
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
    return h.ravel()


def save_plots(history_dict, y_test, prob_test, model_label, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    epochs = range(1, len(history_dict["loss"]) + 1)

    axes[0].plot(epochs, history_dict["loss"], marker="o", label="Entrenamiento")
    axes[0].plot(epochs, history_dict["val_loss"], marker="s", label="Validación")
    axes[0].set_title(f"Pérdida (Binary Crossentropy) - {model_label}")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Pérdida")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_dict["accuracy"], marker="o", label="Entrenamiento")
    axes[1].plot(epochs, history_dict["val_accuracy"], marker="s", label="Validación")
    axes[1].set_title(f"Accuracy - {model_label}")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    curvas_path = os.path.join(out_dir, "curvas_entrenamiento_mlp.png")
    fig.savefig(curvas_path, dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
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
    axes[1].set_title(f"Curva Precision-Recall (Prueba interna) - {model_label}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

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
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    X_train_raw, y_train = df_train[FEATURE_COLUMNS], df_train[TARGET_COL].values
    X_val_raw, y_val = df_val[FEATURE_COLUMNS], df_val[TARGET_COL].values
    X_test_raw, y_test = df_test[FEATURE_COLUMNS], df_test[TARGET_COL].values

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw).astype(np.float32)
    X_val = preprocessor.transform(X_val_raw).astype(np.float32)
    X_test = preprocessor.transform(X_test_raw).astype(np.float32)

    prep_path = "artifacts/model/preprocessor.joblib"
    joblib.dump(preprocessor, prep_path)

    # Baselines comparativos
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

    # Deep Learning 1: MLP Base (sin pesos de clase)
    print("Entrenando MLP Base (64-32)...")
    mlp_base = build_mlp_base(X_train.shape[1])
    es_base = tf.keras.callbacks.EarlyStopping(
        monitor="val_pr_auc", mode="max", patience=4, restore_best_weights=True
    )
    hist_base = mlp_base.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=1024,
        callbacks=[es_base],
        verbose=2,
    )
    base_val_prob = mlp_base.predict(X_val, batch_size=2048, verbose=0).ravel()
    base_thr, base_f1 = select_threshold_val(y_val, base_val_prob)

    # Deep Learning 2: MLP Wong-inspired (128-64-32 con class_weight)
    classes = np.array([0, 1])
    cw_vals = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    cw_dict = {0: float(cw_vals[0]), 1: float(cw_vals[1])}
    print("Entrenando MLP Deep Learning (128-64-32, class_weight):", cw_dict)
    mlp_wong = build_mlp_wong(X_train.shape[1])
    es_wong = tf.keras.callbacks.EarlyStopping(
        monitor="val_pr_auc", mode="max", patience=4, restore_best_weights=True
    )
    hist_wong = mlp_wong.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=1024,
        class_weight=cw_dict,
        callbacks=[es_wong],
        verbose=2,
    )
    wong_val_prob = mlp_wong.predict(X_val, batch_size=2048, verbose=0).ravel()
    wong_thr, wong_f1 = select_threshold_val(y_val, wong_val_prob)

    comparacion_val = {
        "logistic_regression_ref": {
            "roc_auc": float(roc_auc_score(y_val, lr_val_prob)),
            "pr_auc": float(average_precision_score(y_val, lr_val_prob)),
            "f1_opt_val": lr_f1,
            "umbral_val": lr_thr,
            "accuracy_05": float(accuracy_score(y_val, (lr_val_prob >= 0.5).astype(int))),
        },
        "hist_gradient_boosting_ref": {
            "roc_auc": float(roc_auc_score(y_val, hgb_val_prob)),
            "pr_auc": float(average_precision_score(y_val, hgb_val_prob)),
            "f1_opt_val": hgb_f1,
            "umbral_val": hgb_thr,
            "accuracy_05": float(accuracy_score(y_val, (hgb_val_prob >= 0.5).astype(int))),
        },
        "mlp_base_64_32": {
            "roc_auc": float(roc_auc_score(y_val, base_val_prob)),
            "pr_auc": float(average_precision_score(y_val, base_val_prob)),
            "f1_opt_val": base_f1,
            "umbral_val": base_thr,
            "accuracy_05": float(accuracy_score(y_val, (base_val_prob >= 0.5).astype(int))),
        },
        "mlp_wong_128_64_32_cw": {
            "roc_auc": float(roc_auc_score(y_val, wong_val_prob)),
            "pr_auc": float(average_precision_score(y_val, wong_val_prob)),
            "f1_opt_val": wong_f1,
            "umbral_val": wong_thr,
            "accuracy_05": float(accuracy_score(y_val, (wong_val_prob >= 0.5).astype(int))),
        },
    }
    print("Comparación en validación:", json.dumps(comparacion_val, indent=2))

    # Seleccionar la mejor arquitectura Deep Learning en validación por PR-AUC
    dl_candidates = ["mlp_base_64_32", "mlp_wong_128_64_32_cw"]
    selected_name = max(dl_candidates, key=lambda k: comparacion_val[k]["pr_auc"])
    if selected_name == "mlp_wong_128_64_32_cw":
        selected_model = mlp_wong
        selected_history = hist_wong
        selected_thr = wong_thr
        prob_val = wong_val_prob
    else:
        selected_model = mlp_base
        selected_history = hist_base
        selected_thr = base_thr
        prob_val = base_val_prob

    mlp_path = "artifacts/model/mlp_prematuro.keras"
    npz_path = "artifacts/model/mlp_weights.npz"
    selected_model.save(mlp_path)
    export_mlp_weights_npz(selected_model, npz_path)
    joblib.dump(hgb, "artifacts/model/hgb_baseline.joblib")
    joblib.dump(lr, "artifacts/model/lr_baseline.joblib")

    prob_train = selected_model.predict(X_train, batch_size=2048, verbose=0).ravel()
    prob_test = selected_model.predict(X_test, batch_size=2048, verbose=0).ravel()

    # Verificar equivalencia de serialización (.keras y .npz)
    sample_X = X_test[:200]
    keras_loaded = tf.keras.models.load_model(mlp_path)
    prob_keras = keras_loaded.predict(sample_X, verbose=0).ravel()
    prob_npz = predict_mlp_npz(sample_X, npz_path)
    max_diff_keras = float(np.max(np.abs(prob_test[:200] - prob_keras)))
    max_diff_npz = float(np.max(np.abs(prob_test[:200] - prob_npz)))
    assert max_diff_keras < 1e-5, f"Diferencia .keras: {max_diff_keras}"
    assert max_diff_npz < 1e-5, f"Diferencia .npz: {max_diff_npz}"
    print(f"Serialización verificada: diff .keras={max_diff_keras:.2e}, diff .npz={max_diff_npz:.2e}")

    mask_br = (df_test["pais"] == "BR").values
    mask_us = (df_test["pais"] == "US").values

    history_clean = {k: [float(v) for v in vals] for k, vals in selected_history.history.items()}
    curvas_path, eval_path = save_plots(
        history_clean, y_test, prob_test, selected_name, "artifacts/results"
    )

    resultados = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "fecha": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "modelo_seleccionado": selected_name,
        "modelo_tipo": "Deep Learning (MLP Keras)",
        "referencia_cientifica": "Wong et al. (2022), Sci Rep, doi:10.1038/s41598-022-23782-w (adaptacion inspirada tabular)",
        "modelo_version": MODEL_VERSION,
        "artefacto_modelo": mlp_path,
        "artefacto_pesos_ligeros": npz_path,
        "artefacto_preprocesador": prep_path,
        "fuentes": ["SINASC Brasil 2024", "CDC/NCHS EE. UU. 2024"],
        "prueba_ecuador_externa": None,
        "clase_positiva": {"valor": POSITIVE_LABEL, "nombre": POSITIVE_NAME},
        "clase_negativa": {"valor": 0, "nombre": NEGATIVE_NAME},
        "matriz_orientacion": "Filas=Real [0: A termino, 1: Prematuro], Columnas=Predicho [0: A termino, 1: Prematuro]; [[TN, FP], [FN, TP]]",
        "criterio_umbral": "Maximo F1 en conjunto de validacion",
        "umbral_validacion": selected_thr,
        "particion": "temporal_estricta por mes de nacimiento (mes 1-8 train, 9-10 val, 11-12 test)",
        "comparacion_validacion": comparacion_val,
        "metricas": {
            "train": compute_metrics(y_train, prob_train, selected_thr),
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
    print("Resultados guardados en artifacts/results/resultados.json")


if __name__ == "__main__":
    run_training()
