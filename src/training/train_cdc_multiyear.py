import hashlib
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
import zipfile_deflate64  # noqa: F401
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

OUT_DIR = "artifacts/cdc_multiyear"
os.makedirs(OUT_DIR, exist_ok=True)

COLS_8_NUM = ["edad_madre", "embarazos_previos", "partos_previos", "hijos_vivos_previos", "perdidas_previas"]
COLS_8_CAT = ["estado_civil", "nivel_educacion", "pluralidad"]

COLS_16_NUM = COLS_8_NUM + ["rf_cesarn", "bmi", "cig0_r", "ilp_r11"]
COLS_16_CAT = COLS_8_CAT + ["rf_ppterm", "rf_pdiab", "rf_phype", "rf_inftr"]


def _yn(ch):
    return 1 if ch == "Y" else (0 if ch == "N" else -1)


def _si(s, lo, hi):
    s = s.strip()
    if not s.isdigit():
        return np.nan
    v = int(s)
    return float(v) if lo <= v <= hi else np.nan


def _sf(s, lo, hi):
    s = s.strip()
    try:
        v = float(s)
        return v if lo <= v <= hi else np.nan
    except ValueError:
        return np.nan


def parse_cdc_zip(zip_path, step=12, max_n=300_000):
    rows = []
    total_raw = 0
    with zipfile.ZipFile(zip_path) as z:
        with z.open(z.namelist()[0]) as f:
            for i, raw in enumerate(f):
                total_raw += 1
                if i % step != 0:
                    continue
                line = raw.decode("utf-8", errors="replace")
                oer3 = line[502:503]
                if oer3 not in ("1", "2"):
                    continue
                mm = int(line[12:14]) if line[12:14].isdigit() else 0
                if mm < 1 or mm > 12:
                    continue

                plive = _si(line[170:172], 0, 20)
                pdead = _si(line[172:174], 0, 20)
                pterm = _si(line[174:176], 0, 20)
                partos = min(20.0, plive + pdead) if not (np.isnan(plive) or np.isnan(pdead)) else np.nan
                emb = min(20.0, partos + pterm) if not (np.isnan(partos) or np.isnan(pterm)) else np.nan
                perd = min(20.0, pdead + pterm) if not (np.isnan(pdead) or np.isnan(pterm)) else np.nan

                rows.append(
                    {
                        "mes_nacimiento": mm,
                        "prematuro": 1 if oer3 == "1" else 0,
                        "edad_madre": _si(line[74:76], 10, 56),
                        "estado_civil": 1 if line[119:120] == "1" else (0 if line[119:120] == "2" else -1),
                        "nivel_educacion": {"1": 0, "2": 1, "3": 2, "4": 3, "5": 3, "6": 4, "7": 4, "8": 4}.get(line[123:124], -1),
                        "embarazos_previos": emb,
                        "partos_previos": partos,
                        "hijos_vivos_previos": plive,
                        "perdidas_previas": perd,
                        "pluralidad": {"1": 1, "2": 2, "3": 3, "4": 3}.get(line[453:454], -1),
                        "rf_ppterm": _yn(line[317:318]),
                        "rf_pdiab": _yn(line[312:313]),
                        "rf_phype": _yn(line[314:315]),
                        "rf_cesarn": _si(line[331:333], 0, 20),
                        "bmi": _sf(line[282:286], 12.0, 70.0),
                        "cig0_r": _si(line[260:261], 0, 3),
                        "rf_inftr": _yn(line[324:325]),
                        "ilp_r11": _si(line[216:218], 0, 10),
                    }
                )
                if len(rows) >= max_n:
                    break
    return pd.DataFrame(rows), total_raw


def _ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def _metrics(y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prev = float(np.mean(y_true))
    return {
        "n": int(len(y_true)),
        "prematuros": int(np.sum(y_true)),
        "prevalencia": prev,
        "accuracy_trivial_mayoritaria": float(max(prev, 1.0 - prev)),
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
        "fp_por_tp": float(fp / tp) if tp > 0 else None,
        "matriz_confusion": [[tn, fp], [fn, tp]],
    }


def _select_threshold(y_val, p_val):
    best_f1, thr_f1 = -1.0, 0.15
    for t in np.round(np.arange(0.05, 0.50, 0.01), 2):
        yp = (p_val >= t).astype(int)
        if yp.sum() == 0:
            continue
        f1 = f1_score(y_val, yp, zero_division=0)
        if f1 > best_f1:
            best_f1, thr_f1 = f1, float(t)
    return thr_f1


def build_prep(num_cols, cat_cols):
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def build_mlp(dim):
    m = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(dim,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    m.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="roc_auc"), tf.keras.metrics.AUC(name="pr_auc", curve="PR")],
    )
    return m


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


def run_scheme(name, num_cols, cat_cols, df_tr, df_es, df_va, df_te, df_24):
    y_tr = df_tr["prematuro"].to_numpy()
    y_es = df_es["prematuro"].to_numpy()
    y_va = df_va["prematuro"].to_numpy()
    y_te = df_te["prematuro"].to_numpy()
    y_24 = df_24["prematuro"].to_numpy()

    prep = build_prep(num_cols, cat_cols)
    X_tr = prep.fit_transform(df_tr[num_cols + cat_cols]).astype(np.float32)
    X_es = prep.transform(df_es[num_cols + cat_cols]).astype(np.float32)
    X_va = prep.transform(df_va[num_cols + cat_cols]).astype(np.float32)
    X_te = prep.transform(df_te[num_cols + cat_cols]).astype(np.float32)
    X_24 = prep.transform(df_24[num_cols + cat_cols]).astype(np.float32)

    lr = LogisticRegression(max_iter=600, random_state=SEED)
    lr.fit(X_tr, y_tr)
    thr_lr = _select_threshold(y_va, lr.predict_proba(X_va)[:, 1])

    hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, random_state=SEED)
    hgb.fit(X_tr, y_tr)
    thr_hgb = _select_threshold(y_va, hgb.predict_proba(X_va)[:, 1])

    mlp = build_mlp(X_tr.shape[1])
    es = tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=4, restore_best_weights=True)
    hist = mlp.fit(X_tr, y_tr, validation_data=(X_es, y_es), epochs=20, batch_size=1024, callbacks=[es], verbose=0)

    p_tr = mlp.predict(X_tr, batch_size=2048, verbose=0).ravel()
    p_va = mlp.predict(X_va, batch_size=2048, verbose=0).ravel()
    p_te = mlp.predict(X_te, batch_size=2048, verbose=0).ravel()
    p_24 = mlp.predict(X_24, batch_size=2048, verbose=0).ravel()
    thr_mlp = _select_threshold(y_va, p_va)

    keras_path = os.path.join(OUT_DIR, f"mlp_{name}.keras")
    npz_path = os.path.join(OUT_DIR, f"mlp_{name}_weights.npz")
    prep_path = os.path.join(OUT_DIR, f"preprocessor_{name}.joblib")
    mlp.save(keras_path)
    export_npz(mlp, npz_path)
    joblib.dump(prep, prep_path)

    ker_loaded = tf.keras.models.load_model(keras_path)
    p_ker = ker_loaded.predict(X_te[:16], verbose=0).ravel()
    p_npz = predict_npz(npz_path, X_te[:16])

    return {
        "n_features_codificadas": int(X_tr.shape[1]),
        "umbrales": {"lr": thr_lr, "hgb": thr_hgb, "mlp": thr_mlp},
        "lr_test_2023_m9_12": _metrics(y_te, lr.predict_proba(X_te)[:, 1], thr_lr),
        "hgb_test_2023_m9_12": _metrics(y_te, hgb.predict_proba(X_te)[:, 1], thr_hgb),
        "mlp_train_2022": _metrics(y_tr, p_tr, thr_mlp),
        "mlp_val_2023_m5_8": _metrics(y_va, p_va, thr_mlp),
        "mlp_test_2023_m9_12": _metrics(y_te, p_te, thr_mlp),
        "mlp_exploratoria_2024": _metrics(y_24, p_24, thr_mlp),
        "historia": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
        "equivalencia_keras_npz": {
            "diff_keras_vs_mem": float(np.max(np.abs(p_ker - p_te[:16]))),
            "diff_npz_vs_keras": float(np.max(np.abs(p_npz - p_ker))),
        },
    }


def main():
    df22, raw22 = parse_cdc_zip("data/raw/cdc/Nat2022us.zip", step=12, max_n=300_000)
    df23, raw23 = parse_cdc_zip("data/raw/cdc/Nat2023us.zip", step=12, max_n=300_000)
    df24, raw24 = parse_cdc_zip("data/raw/cdc/Nat2024us.zip", step=14, max_n=250_000)

    df_es = df23[df23["mes_nacimiento"].between(1, 4)].reset_index(drop=True)
    df_va = df23[df23["mes_nacimiento"].between(5, 8)].reset_index(drop=True)
    df_te = df23[df23["mes_nacimiento"].between(9, 12)].reset_index(drop=True)

    res_a = run_scheme("cdc_8cols", COLS_8_NUM, COLS_8_CAT, df22, df_es, df_va, df_te, df24)
    res_b = run_scheme("cdc_16cols", COLS_16_NUM, COLS_16_CAT, df22, df_es, df_va, df_te, df24)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, r in [("CDC-A (8 comunes)", res_a), ("CDC-B (16 clínicas)", res_b)]:
        ep = range(1, len(r["historia"]["loss"]) + 1)
        axes[0].plot(ep, r["historia"]["val_loss"], marker="o", label=label)
        axes[1].plot(ep, r["historia"]["val_pr_auc"], marker="o", label=label)
    axes[0].set_title("Pérdida Validación Early-Stop (CDC 2023 m1-4)")
    axes[0].set_xlabel("Época")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_title("PR-AUC Validación Early-Stop (CDC 2023 m1-4)")
    axes[1].set_xlabel("Época")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "curvas_cdc_multiyear.png"), dpi=140)
    plt.close()

    hashes = {}
    for yr in [2022, 2023, 2024]:
        p = f"data/raw/cdc/Nat{yr}us.zip"
        hashes[f"Nat{yr}us.zip"] = hashlib.sha256(open(p, "rb").read()).hexdigest()

    out = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "fecha": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "entorno": {"python": sys.version.split()[0], "platform": platform.platform(), "tensorflow": tf.__version__},
        "fuentes_sha256": hashes,
        "conteos": {
            "cdc_2022_raw_leido": raw22,
            "cdc_2022_train": int(len(df22)),
            "cdc_2023_raw_leido": raw23,
            "cdc_2023_es_m1_4": int(len(df_es)),
            "cdc_2023_val_m5_8": int(len(df_va)),
            "cdc_2023_test_intacto_m9_12": int(len(df_te)),
            "cdc_2024_raw_leido": raw24,
            "cdc_2024_exploratoria": int(len(df24)),
        },
        "missing_rates_cdc_2022": {c: float(df22[c].isna().mean()) for c in COLS_16_NUM},
        "CDC_A_8cols": res_a,
        "CDC_B_16cols": res_b,
    }
    with open(os.path.join(OUT_DIR, "resultados_cdc_multiyear.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("CDC-A test 2023 m9-12 ROC-AUC:", round(res_a["mlp_test_2023_m9_12"]["roc_auc"], 4), "PR-AUC:", round(res_a["mlp_test_2023_m9_12"]["pr_auc"], 4))
    print("CDC-B test 2023 m9-12 ROC-AUC:", round(res_b["mlp_test_2023_m9_12"]["roc_auc"], 4), "PR-AUC:", round(res_b["mlp_test_2023_m9_12"]["pr_auc"], 4))
    print("CDC-B LR ROC-AUC:", round(res_b["lr_test_2023_m9_12"]["roc_auc"], 4), "HGB ROC-AUC:", round(res_b["hgb_test_2023_m9_12"]["roc_auc"], 4))


if __name__ == "__main__":
    main()
