import hashlib
import io
import json
import os
import platform
import sys
import zipfile
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

OUT_DIR = "artifacts/endi_r2_experimento"
os.makedirs(OUT_DIR, exist_ok=True)
ZIP_PATH = "data/raw/endi/2.Datos_abiertos_ENDI_R2.zip"

BASE_COLS = [
    "edad_madre_parto",
    "hijos_vivos_previos_aprox",
    "perdidas_previas",
    "estado_civil",
    "nivel_educacion",
]

EXTRA_NUM_COLS = [
    "sem_primer_control",
]

EXTRA_CAT_COLS = [
    "deseo_embarazo",
    "tuvo_control_prenatal",
    "acido_folico_previo",
    "vih_antes_20s",
    "anemia_antes_20s",
    "orina_antes_20s",
    "torchs_antes_20s",
    "etnia",
    "area",
    "region",
    "quintil",
]


def _ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def _metrics(y_true, y_prob, thr, sample_weight=None):
    y_pred = (y_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    out = {
        "n": int(len(y_true)),
        "prevalencia": float(np.mean(y_true)),
        "umbral": float(thr),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "especificidad": float(spec),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece_10_bins": _ece(y_true, y_prob),
        "matriz_confusion": [[tn, fp], [fn, tp]],
    }
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=float)
        out["roc_auc_ponderado"] = float(roc_auc_score(y_true, y_prob, sample_weight=w))
        out["pr_auc_ponderado"] = float(average_precision_score(y_true, y_prob, sample_weight=w))
        out["recall_ponderado"] = float(recall_score(y_true, y_pred, sample_weight=w, zero_division=0))
        out["accuracy_ponderado"] = float(accuracy_score(y_true, y_pred, sample_weight=w))
    return out


def _select_thresholds(y_val, p_val):
    grid = np.round(np.arange(0.05, 0.95, 0.01), 2)
    best_f1, thr_f1 = -1.0, 0.50
    thr_r25, best_dist = 0.50, 1e9
    for t in grid:
        yp = (p_val >= t).astype(int)
        if yp.sum() == 0:
            continue
        f1 = f1_score(y_val, yp, zero_division=0)
        rec = recall_score(y_val, yp, zero_division=0)
        if f1 > best_f1:
            best_f1, thr_f1 = f1, float(t)
        dist = abs(rec - 0.28)
        if dist < best_dist:
            best_dist, thr_r25 = dist, float(t)
    return thr_f1, thr_r25


def _clean_cat(series):
    s = series.astype(str).str.strip()
    s = s.replace({".": "Desconocido", "nan": "Desconocido", "None": "Desconocido", "NS/NR": "Desconocido", "88": "Desconocido"})
    return s


def load_endi_dataset():
    with zipfile.ZipFile(ZIP_PATH) as z:
        sn = pd.read_csv(
            io.BytesIO(z.read("2. Datos_abiertos_ENDI_R2_vc/BDD_ENDI_R2_f2_salud_ninez/BDD_ENDI_R2_f2_salud_ninez.csv")),
            sep=";",
            dtype={"id_mef": str, "id_hogar": str, "id_per": str, "id_upm": str},
            low_memory=False,
        )
        mef = pd.read_csv(
            io.BytesIO(z.read("2. Datos_abiertos_ENDI_R2_vc/BDD_ENDI_R2_f2_mef/BDD_ENDI_R2_f2_mef.csv")),
            sep=";",
            dtype={"id_mef": str, "id_hogar": str},
            low_memory=False,
        )
        per = pd.read_csv(
            io.BytesIO(z.read("2. Datos_abiertos_ENDI_R2_vc/BDD_ENDI_R2_f1_personas/BDD_ENDI_R2_f1_personas.csv")),
            sep=";",
            dtype={"id_mef": str, "id_hogar": str, "id_per": str},
            low_memory=False,
        )

    mef_sub = mef[["id_mef", "f2_s1_101", "f2_s2_228_1", "f2_s2_232_1", "f2_s2_233_4"]].drop_duplicates("id_mef")
    per_mef = per[per["id_mef"].notna() & (per["id_mef"] != ".")][
        ["id_mef", "f1_s1_18", "nivins_mef", "etnia", "quintil"]
    ].drop_duplicates("id_mef")
    per_child = per[["id_per", "edaddias"]].drop_duplicates("id_per")

    df = sn.merge(mef_sub, on="id_mef", how="left").merge(per_mef, on="id_mef", how="left").merge(per_child, on="id_per", how="left")

    total_bruto = len(df)
    df = df[df["ord_hijo"] == 1].copy()
    total_ord1 = len(df)

    sem = pd.to_numeric(df["f2_s4d_432"], errors="coerce")
    valid_mask = (sem >= 20) & (sem < 88) & (df["f2_s4d_433"].isin(["A tiempo", "Prematuro", "Posmaduro"]))
    df = df[valid_mask].copy()
    df["prematuro"] = (pd.to_numeric(df["f2_s4d_432"], errors="coerce") < 37).astype(int)

    edaddias = pd.to_numeric(df["edaddias"], errors="coerce")
    edad_entrevista = pd.to_numeric(df["f2_s1_101"], errors="coerce")
    df["edad_madre_parto"] = np.where(edaddias.notna(), edad_entrevista - (edaddias / 365.25), edad_entrevista)
    df["edad_madre_parto"] = df["edad_madre_parto"].clip(12, 55)

    hijos_tot = pd.to_numeric(df["f2_s2_233_4"], errors="coerce")
    df["hijos_vivos_previos_aprox"] = np.maximum(0.0, hijos_tot - 1.0)

    p1 = pd.to_numeric(df["f2_s2_228_1"], errors="coerce").fillna(0.0)
    p2 = pd.to_numeric(df["f2_s2_232_1"], errors="coerce").fillna(0.0)
    df["perdidas_previas"] = np.clip(p1 + p2, 0.0, 15.0)

    df["estado_civil"] = _clean_cat(df["f1_s1_18"])
    df["nivel_educacion"] = _clean_cat(df["nivins_mef"])

    df["sem_primer_control"] = pd.to_numeric(df["f2_s4b_405"], errors="coerce")
    df["deseo_embarazo"] = _clean_cat(df["f2_s4a_403"])
    df["tuvo_control_prenatal"] = _clean_cat(df["f2_s4b_404"])
    df["acido_folico_previo"] = _clean_cat(df["f2_s4b_408"])
    df["vih_antes_20s"] = _clean_cat(df["f2_s4b_415"])
    df["anemia_antes_20s"] = _clean_cat(df["f2_s4b_418_a"])
    df["orina_antes_20s"] = _clean_cat(df["f2_s4b_420_a"])
    df["torchs_antes_20s"] = _clean_cat(df["f2_s4b_422_a"])
    df["etnia"] = _clean_cat(df["etnia"])
    df["area"] = _clean_cat(df["area"])
    df["region"] = _clean_cat(df["region"])
    df["quintil"] = _clean_cat(df["quintil"])
    df["fexp_num"] = pd.to_numeric(df["fexp"], errors="coerce").fillna(1.0)

    stats = {
        "total_bruto_salud_ninez": int(total_bruto),
        "madres_unicas_ord_hijo_1": int(total_ord1),
        "validos_finales": int(len(df)),
        "excluidos_etiqueta_invalida": int(total_ord1 - len(df)),
        "prematuros": int(df["prematuro"].sum()),
        "no_prematuros": int((1 - df["prematuro"]).sum()),
        "prevalencia": float(df["prematuro"].mean()),
    }
    return df.reset_index(drop=True), stats


def build_preprocessor(num_cols, cat_cols):
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Desconocido")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )


def build_mlp(input_dim):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.30),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.20),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="roc_auc"), tf.keras.metrics.AUC(name="pr_auc", curve="PR")],
    )
    return model


def export_npz(keras_model, npz_path):
    arrays = {}
    meta = []
    for idx, layer in enumerate(keras_model.layers):
        if isinstance(layer, tf.keras.layers.Dense):
            w, b = layer.get_weights()
            arrays[f"l{idx}_w"] = w.astype(np.float32)
            arrays[f"l{idx}_b"] = b.astype(np.float32)
            meta.append({"idx": idx, "type": "dense", "activation": layer.activation.__name__})
        elif isinstance(layer, tf.keras.layers.BatchNormalization):
            gamma, beta, mean, var = layer.get_weights()
            arrays[f"l{idx}_gamma"] = gamma.astype(np.float32)
            arrays[f"l{idx}_beta"] = beta.astype(np.float32)
            arrays[f"l{idx}_mean"] = mean.astype(np.float32)
            arrays[f"l{idx}_var"] = var.astype(np.float32)
            meta.append({"idx": idx, "type": "bn", "epsilon": float(layer.epsilon)})
    arrays["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(npz_path, **arrays)


def predict_npz(npz_path, X):
    data = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"]))
    h = X.astype(np.float32)
    for info in meta:
        idx = info["idx"]
        if info["type"] == "dense":
            h = h @ data[f"l{idx}_w"] + data[f"l{idx}_b"]
            if info["activation"] == "relu":
                h = np.maximum(0.0, h)
            elif info["activation"] == "sigmoid":
                h = 1.0 / (1.0 + np.exp(-np.clip(h, -40.0, 40.0)))
        elif info["type"] == "bn":
            h = data[f"l{idx}_gamma"] * (h - data[f"l{idx}_mean"]) / np.sqrt(data[f"l{idx}_var"] + info["epsilon"]) + data[f"l{idx}_beta"]
    return h.ravel()


def run_variant(name, num_cols, cat_cols, df_tr, df_va, df_te, export_artifacts=False):
    y_tr = df_tr["prematuro"].to_numpy()
    y_va = df_va["prematuro"].to_numpy()
    y_te = df_te["prematuro"].to_numpy()
    w_te = df_te["fexp_num"].to_numpy()

    prep = build_preprocessor(num_cols, cat_cols)
    X_tr = prep.fit_transform(df_tr[num_cols + cat_cols]).astype(np.float32)
    X_va = prep.transform(df_va[num_cols + cat_cols]).astype(np.float32)
    X_te = prep.transform(df_te[num_cols + cat_cols]).astype(np.float32)

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
    cw_dict = {0: float(cw[0]), 1: float(cw[1])}

    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    lr.fit(X_tr, y_tr)
    p_lr_va = lr.predict_proba(X_va)[:, 1]
    p_lr_te = lr.predict_proba(X_te)[:, 1]
    thr_lr_f1, _ = _select_thresholds(y_va, p_lr_va)

    hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05, class_weight="balanced", random_state=SEED)
    hgb.fit(X_tr, y_tr)
    p_hgb_va = hgb.predict_proba(X_va)[:, 1]
    p_hgb_te = hgb.predict_proba(X_te)[:, 1]
    thr_hgb_f1, _ = _select_thresholds(y_va, p_hgb_va)

    mlp = build_mlp(X_tr.shape[1])
    es = tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=8, restore_best_weights=True)
    hist = mlp.fit(
        X_tr,
        y_tr,
        validation_data=(X_va, y_va),
        epochs=40,
        batch_size=256,
        class_weight=cw_dict,
        callbacks=[es],
        verbose=0,
    )

    p_mlp_tr = mlp.predict(X_tr, verbose=0).ravel()
    p_mlp_va = mlp.predict(X_va, verbose=0).ravel()
    p_mlp_te = mlp.predict(X_te, verbose=0).ravel()
    thr_f1, thr_r28 = _select_thresholds(y_va, p_mlp_va)

    res = {
        "n_features_codificadas": int(X_tr.shape[1]),
        "umbrales_mlp": {"umbral_f1": thr_f1, "umbral_sensibilidad": thr_r28},
        "lr_test": _metrics(y_te, p_lr_te, thr_lr_f1, sample_weight=w_te),
        "hgb_test": _metrics(y_te, p_hgb_te, thr_hgb_f1, sample_weight=w_te),
        "mlp_train_f1": _metrics(y_tr, p_mlp_tr, thr_f1),
        "mlp_val_f1": _metrics(y_va, p_mlp_va, thr_f1),
        "mlp_val_sens": _metrics(y_va, p_mlp_va, thr_r28),
        "mlp_test_f1": _metrics(y_te, p_mlp_te, thr_f1, sample_weight=w_te),
        "mlp_test_sens": _metrics(y_te, p_mlp_te, thr_r28, sample_weight=w_te),
        "historia": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
    }

    if export_artifacts:
        keras_path = os.path.join(OUT_DIR, f"mlp_endi_{name}.keras")
        npz_path = os.path.join(OUT_DIR, f"mlp_endi_{name}_weights.npz")
        prep_path = os.path.join(OUT_DIR, f"preprocessor_endi_{name}.joblib")
        mlp.save(keras_path)
        export_npz(mlp, npz_path)
        joblib.dump(prep, prep_path)

        ker_loaded = tf.keras.models.load_model(keras_path)
        p_ker = ker_loaded.predict(X_te[:16], verbose=0).ravel()
        p_npz = predict_npz(npz_path, X_te[:16])
        res["verificacion_equivalencia"] = {
            "diff_keras_vs_mem": float(np.max(np.abs(p_ker - p_mlp_te[:16]))),
            "diff_npz_vs_keras": float(np.max(np.abs(p_npz - p_ker))),
        }

    return res


def main():
    df, data_stats = load_endi_dataset()
    sgkf1 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev_idx, test_idx = next(sgkf1.split(df, df["prematuro"], df["id_upm"]))
    df_dev = df.iloc[dev_idx].reset_index(drop=True)
    df_te = df.iloc[test_idx].reset_index(drop=True)

    sgkf2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr_idx, va_idx = next(sgkf2.split(df_dev, df_dev["prematuro"], df_dev["id_upm"]))
    df_tr = df_dev.iloc[tr_idx].reset_index(drop=True)
    df_va = df_dev.iloc[va_idx].reset_index(drop=True)

    assert len(set(df_tr["id_upm"]) & set(df_te["id_upm"])) == 0
    assert len(set(df_va["id_upm"]) & set(df_te["id_upm"])) == 0
    assert len(set(df_tr["id_upm"]) & set(df_va["id_upm"])) == 0

    num_a = ["edad_madre_parto", "hijos_vivos_previos_aprox", "perdidas_previas"]
    cat_a = ["estado_civil", "nivel_educacion"]
    res_a = run_variant("A_base", num_a, cat_a, df_tr, df_va, df_te, export_artifacts=True)

    num_b = num_a + EXTRA_NUM_COLS
    cat_b = cat_a + EXTRA_CAT_COLS
    res_b = run_variant("B_ampliado", num_b, cat_b, df_tr, df_va, df_te, export_artifacts=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, r in [("A Base ENDI", res_a), ("B Ampliado (<20s)", res_b)]:
        ep = range(1, len(r["historia"]["loss"]) + 1)
        axes[0].plot(ep, r["historia"]["val_loss"], marker="o", label=label)
        axes[1].plot(ep, r["historia"]["val_pr_auc"], marker="o", label=label)
    axes[0].set_title("Pérdida en Validación (ENDI R2)")
    axes[0].set_xlabel("Época")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_title("PR-AUC en Validación (ENDI R2)")
    axes[1].set_xlabel("Época")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "curvas_endi_r2.png"), dpi=140)
    plt.close()

    with open(ZIP_PATH, "rb") as f:
        zip_sha = hashlib.sha256(f.read()).hexdigest()

    output = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "fecha": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "entorno": {"python": sys.version.split()[0], "platform": platform.platform(), "tensorflow": tf.__version__},
        "fuente": {"archivo": ZIP_PATH, "sha256": zip_sha},
        "datos": data_stats,
        "particiones_por_id_upm": {
            "train": {"n": int(len(df_tr)), "prematuros": int(df_tr["prematuro"].sum()), "prevalencia": float(df_tr["prematuro"].mean()), "upms": int(df_tr["id_upm"].nunique())},
            "val": {"n": int(len(df_va)), "prematuros": int(df_va["prematuro"].sum()), "prevalencia": float(df_va["prematuro"].mean()), "upms": int(df_va["id_upm"].nunique())},
            "test": {"n": int(len(df_te)), "prematuros": int(df_te["prematuro"].sum()), "prevalencia": float(df_te["prematuro"].mean()), "upms": int(df_te["id_upm"].nunique())},
        },
        "variables": {"A_base": num_a + cat_a, "B_ampliado": num_b + cat_b},
        "A_base": res_a,
        "B_ampliado": res_b,
    }

    with open(os.path.join(OUT_DIR, "resultados_endi_r2.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("A_base test ROC-AUC:", round(res_a["mlp_test_f1"]["roc_auc"], 4), "PR-AUC:", round(res_a["mlp_test_f1"]["pr_auc"], 4))
    print("B_ampliado test ROC-AUC:", round(res_b["mlp_test_f1"]["roc_auc"], 4), "PR-AUC:", round(res_b["mlp_test_f1"]["pr_auc"], 4))
    print("B_ampliado LR ROC-AUC:", round(res_b["lr_test"]["roc_auc"], 4), "HGB ROC-AUC:", round(res_b["hgb_test"]["roc_auc"], 4))


if __name__ == "__main__":
    main()
