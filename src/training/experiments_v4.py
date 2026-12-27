"""Experimentos focalizados (A: solo Ecuador, B: combinado Intl+EC, C: ajuste/calibración, D: ensamble 3 MLPs)."""

import json
import os
import zipfile
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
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
from sklearn.utils.class_weight import compute_class_weight

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

from src.inference import load_artifacts, predict_batch_raw  # noqa: E402
from src.schema import (  # noqa: E402
    CATEGORICAL_FEATURES,
    DERIVED_NUMERIC,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    ObstetricFeatureEngineer,
    TARGET_COL,
)
from src.training.train_and_eval import (  # noqa: E402
    apply_platt_calibrator,
    build_mlp,
    build_preprocessor,
    compute_ece,
    compute_metrics,
    fit_platt_calibrator,
    select_threshold_val,
)

MES_MAP = {
    "Enero": 1,
    "Febrero": 2,
    "Marzo": 3,
    "Abril": 4,
    "Mayo": 5,
    "Junio": 6,
    "Julio": 7,
    "Agosto": 8,
    "Septiembre": 9,
    "Octubre": 10,
    "Noviembre": 11,
    "Diciembre": 12,
}


def load_ecuador_with_month_and_extra(zip_path="data/raw/inec/DATOS_ABIERTOS_ENV_2024.zip"):
    with zipfile.ZipFile(zip_path) as z:
        csv_name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(csv_name) as f:
            raw = pd.read_csv(f, sep=";", dtype=str, low_memory=False)

    sem = pd.to_numeric(raw["sem_gest"], errors="coerce")
    valid = (sem >= 22) & (sem <= 42)
    raw = raw.loc[valid].copy()
    sem = sem.loc[valid]

    df = pd.DataFrame(index=raw.index)
    df["pais"] = "EC"
    df["mes_nacimiento"] = raw["mes_nac"].str.strip().map(MES_MAP).astype(int)
    df[TARGET_COL] = (sem < 37).astype(int)

    df["edad_madre"] = pd.to_numeric(raw["edad_mad"], errors="coerce").where(lambda s: (s >= 10) & (s <= 56))
    num_emb = pd.to_numeric(raw["num_emb"], errors="coerce").where(lambda s: (s >= 1) & (s <= 25))
    num_par = pd.to_numeric(raw["num_par"], errors="coerce").where(lambda s: (s >= 1) & (s <= 25))
    hij_viv = pd.to_numeric(raw["hij_viv"], errors="coerce").where(lambda s: (s >= 1) & (s <= 25))
    hij_vivm = pd.to_numeric(raw["hij_vivm"], errors="coerce").where(lambda s: (s >= 0) & (s <= 20))
    hij_nacm = pd.to_numeric(raw["hij_nacm"], errors="coerce").where(lambda s: (s >= 0) & (s <= 20))

    plur_exact = raw["p_emb"].str.strip().map({"Simple": 1, "Doble": 2, "Triple": 3, "Cuádruple": 4}).fillna(1).astype(float)
    df["embarazos_previos"] = np.clip(num_emb - 1, 0, 20)
    df["partos_previos"] = np.clip(num_par - 1, 0, 20)
    df["hijos_vivos_previos"] = np.clip(hij_viv - plur_exact, 0, 20)
    df["perdidas_previas"] = np.clip(hij_vivm + hij_nacm, 0, 20)

    est_map = {"Casada": 1, "Unida": 1, "Unión de hecho": 1, "Soltera": 0, "Divorciada": 0, "Viuda": 0, "Separada": 0}
    df["estado_civil"] = raw["est_civil"].str.strip().map(est_map).fillna(-1).astype(int)

    niv_map = {
        "Ninguno": 0,
        "Centro de alfabetización": 0,
        "Primaria": 0,
        "Educación Básica": 1,
        "Secundaria": 1,
        "Educación Media / Bachillerato": 2,
        "Superior no universitario": 3,
        "Superior universitario": 4,
        "Postgrado": 4,
    }
    df["nivel_educacion"] = raw["niv_inst"].str.strip().map(niv_map).fillna(-1).astype(int)
    df["pluralidad"] = raw["p_emb"].str.strip().map({"Simple": 1, "Doble": 2, "Triple": 3, "Cuádruple": 3}).fillna(-1).astype(int)

    # Variables adicionales exclusivas de Ecuador (basales antes del resultado)
    df["etnia_ec"] = raw["etnia"].fillna("Sin información").str.strip()
    df["area_res_ec"] = raw["area_res"].fillna("Sin información").str.strip()
    df["sabe_leer_ec"] = raw["sabe_leer"].fillna("Sin información").str.strip()
    df["nac_mad_ec"] = raw["nac_mad"].fillna("Sin información").str.strip()
    return df.reset_index(drop=True)


def train_mlp_model(X_tr, y_tr, X_ca, y_ca, seed=42, use_cw=False, lr=8e-4):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    model = build_mlp(X_tr.shape[1], lr=lr)
    es = tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=4, restore_best_weights=True)
    cw = None
    if use_cw:
        vals = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
        cw = {0: float(vals[0]), 1: float(vals[1])}
    model.fit(
        X_tr,
        y_tr,
        validation_data=(X_ca, y_ca),
        epochs=20,
        batch_size=1024,
        class_weight=cw,
        callbacks=[es],
        verbose=0,
    )
    return model


def run_experiments():
    df_ec = load_ecuador_with_month_and_extra()
    ec_train = df_ec[df_ec["mes_nacimiento"] <= 8].reset_index(drop=True)
    ec_cal = df_ec[df_ec["mes_nacimiento"] == 9].reset_index(drop=True)
    ec_val = df_ec[df_ec["mes_nacimiento"] == 10].reset_index(drop=True)
    ec_test = df_ec[df_ec["mes_nacimiento"] >= 11].reset_index(drop=True)

    df_intl = pd.read_csv("data/processed/natalidad_armonizada.csv.gz")
    intl_train = df_intl[df_intl["split"] == "train"].reset_index(drop=True)
    intl_test = df_intl[df_intl["split"] == "test"].reset_index(drop=True)

    y_ec_tr = ec_train[TARGET_COL].values
    y_ec_ca = ec_cal[TARGET_COL].values
    y_ec_va = ec_val[TARGET_COL].values
    y_ec_te = ec_test[TARGET_COL].values
    y_intl_te = intl_test[TARGET_COL].values

    # 0. Referencia v3.0.0-dl (entrenada solo en Intl) evaluada en ec_val y ec_test
    bundle_v3 = load_artifacts()
    _, p_v3_val = predict_batch_raw(ec_val[FEATURE_COLUMNS], bundle_v3)
    _, p_v3_test = predict_batch_raw(ec_test[FEATURE_COLUMNS], bundle_v3)
    thr_v3 = bundle_v3["threshold"]

    results = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "particion_ecuador": {
            "train_mes_1_8": int(len(ec_train)),
            "cal_mes_9": int(len(ec_cal)),
            "val_mes_10": int(len(ec_val)),
            "test_mes_11_12": int(len(ec_test)),
        },
        "v3_ref_en_ecuador": {
            "val_mes10": compute_metrics(y_ec_va, p_v3_val, thr_v3),
            "test_mes11_12": compute_metrics(y_ec_te, p_v3_test, thr_v3),
        },
        "experimentos": {},
    }
    print("v3_ref val_mes10:", {k: round(v, 4) for k, v in results["v3_ref_en_ecuador"]["val_mes10"].items() if isinstance(v, float)})

    # Experimento A1: Solo Ecuador (8 columnas canónicas)
    prep_a1 = build_preprocessor()
    X_a1_tr = prep_a1.fit_transform(ec_train[FEATURE_COLUMNS]).astype(np.float32)
    X_a1_ca = prep_a1.transform(ec_cal[FEATURE_COLUMNS]).astype(np.float32)
    X_a1_va = prep_a1.transform(ec_val[FEATURE_COLUMNS]).astype(np.float32)
    X_a1_te = prep_a1.transform(ec_test[FEATURE_COLUMNS]).astype(np.float32)

    m_a1 = train_mlp_model(X_a1_tr, y_ec_tr, X_a1_ca, y_ec_ca, seed=42, use_cw=False)
    p_a1_va = m_a1.predict(X_a1_va, batch_size=2048, verbose=0).ravel()
    thr_a1, _ = select_threshold_val(y_ec_va, p_a1_va)
    p_a1_te = m_a1.predict(X_a1_te, batch_size=2048, verbose=0).ravel()
    results["experimentos"]["A1_solo_ecuador_8cols"] = {
        "umbral_val": thr_a1,
        "val_mes10": compute_metrics(y_ec_va, p_a1_va, thr_a1),
        "test_mes11_12": compute_metrics(y_ec_te, p_a1_te, thr_a1),
    }
    print("A1 val_mes10:", {k: round(v, 4) for k, v in results["experimentos"]["A1_solo_ecuador_8cols"]["val_mes10"].items() if isinstance(v, float)})

    # Experimento A2: Solo Ecuador con variables adicionales basales (etnia, area_res, sabe_leer, nac_mad)
    extra_cols = ["etnia_ec", "area_res_ec", "sabe_leer_ec", "nac_mad_ec"]
    ct_a2 = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC_FEATURES + DERIVED_NUMERIC),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES + extra_cols),
        ],
        remainder="drop",
    )
    prep_a2 = Pipeline([("feat_eng_ec", ObstetricFeatureEngineer()), ("ct", ct_a2)])
    # Nota: ObstetricFeatureEngineer solo selecciona FEATURE_COLUMNS, asi que aplicamos feat_eng separado y concatenamos extra_cols
    fe = ObstetricFeatureEngineer()
    tr_a2_df = pd.concat([fe.transform(ec_train[FEATURE_COLUMNS]), ec_train[extra_cols]], axis=1)
    ca_a2_df = pd.concat([fe.transform(ec_cal[FEATURE_COLUMNS]), ec_cal[extra_cols]], axis=1)
    va_a2_df = pd.concat([fe.transform(ec_val[FEATURE_COLUMNS]), ec_val[extra_cols]], axis=1)
    te_a2_df = pd.concat([fe.transform(ec_test[FEATURE_COLUMNS]), ec_test[extra_cols]], axis=1)

    X_a2_tr = ct_a2.fit_transform(tr_a2_df).astype(np.float32)
    X_a2_ca = ct_a2.transform(ca_a2_df).astype(np.float32)
    X_a2_va = ct_a2.transform(va_a2_df).astype(np.float32)
    X_a2_te = ct_a2.transform(te_a2_df).astype(np.float32)

    m_a2 = train_mlp_model(X_a2_tr, y_ec_tr, X_a2_ca, y_ec_ca, seed=42, use_cw=False)
    p_a2_va = m_a2.predict(X_a2_va, batch_size=2048, verbose=0).ravel()
    thr_a2, _ = select_threshold_val(y_ec_va, p_a2_va)
    p_a2_te = m_a2.predict(X_a2_te, batch_size=2048, verbose=0).ravel()
    results["experimentos"]["A2_solo_ecuador_ampliada"] = {
        "umbral_val": thr_a2,
        "val_mes10": compute_metrics(y_ec_va, p_a2_va, thr_a2),
        "test_mes11_12": compute_metrics(y_ec_te, p_a2_te, thr_a2),
    }
    print("A2 val_mes10:", {k: round(v, 4) for k, v in results["experimentos"]["A2_solo_ecuador_ampliada"]["val_mes10"].items() if isinstance(v, float)})

    # Experimento B: Combinado balanceado (Intl BR+US + EC desarrollo, 8 cols canónicas)
    br_tr = intl_train[intl_train["pais"] == "BR"].sample(n=min(142132, len(intl_train[intl_train["pais"] == "BR"])), random_state=42)
    us_tr = intl_train[intl_train["pais"] == "US"].sample(n=min(142132, len(intl_train[intl_train["pais"] == "US"])), random_state=42)
    comb_tr = pd.concat([br_tr[FEATURE_COLUMNS + [TARGET_COL]], us_tr[FEATURE_COLUMNS + [TARGET_COL]], ec_train[FEATURE_COLUMNS + [TARGET_COL]]], ignore_index=True)

    prep_b = build_preprocessor()
    X_b_tr = prep_b.fit_transform(comb_tr[FEATURE_COLUMNS]).astype(np.float32)
    y_b_tr = comb_tr[TARGET_COL].values
    X_b_ca = prep_b.transform(ec_cal[FEATURE_COLUMNS]).astype(np.float32)
    X_b_va = prep_b.transform(ec_val[FEATURE_COLUMNS]).astype(np.float32)
    X_b_te = prep_b.transform(ec_test[FEATURE_COLUMNS]).astype(np.float32)
    X_b_intl_te = prep_b.transform(intl_test[FEATURE_COLUMNS]).astype(np.float32)

    m_b = train_mlp_model(X_b_tr, y_b_tr, X_b_ca, y_ec_ca, seed=42, use_cw=False)
    p_b_ca = m_b.predict(X_b_ca, batch_size=2048, verbose=0).ravel()
    cal_c, cal_i = fit_platt_calibrator(p_b_ca, y_ec_ca)
    p_b_va = apply_platt_calibrator(m_b.predict(X_b_va, batch_size=2048, verbose=0).ravel(), cal_c, cal_i)
    thr_b, _ = select_threshold_val(y_ec_va, p_b_va)
    p_b_te = apply_platt_calibrator(m_b.predict(X_b_te, batch_size=2048, verbose=0).ravel(), cal_c, cal_i)
    p_b_intl_te = apply_platt_calibrator(m_b.predict(X_b_intl_te, batch_size=2048, verbose=0).ravel(), cal_c, cal_i)

    results["experimentos"]["B_combinado_intl_ec_platt"] = {
        "umbral_val": thr_b,
        "val_mes10": compute_metrics(y_ec_va, p_b_va, thr_b),
        "test_ec_mes11_12": compute_metrics(y_ec_te, p_b_te, thr_b),
        "test_intl_mes11_12": compute_metrics(y_intl_te, p_b_intl_te, thr_b),
    }
    print("B val_mes10:", {k: round(v, 4) for k, v in results["experimentos"]["B_combinado_intl_ec_platt"]["val_mes10"].items() if isinstance(v, float)})

    # Experimento C: Combinado con class_weight + Platt en cal_ec
    m_c = train_mlp_model(X_b_tr, y_b_tr, X_b_ca, y_ec_ca, seed=42, use_cw=True)
    p_c_ca = m_c.predict(X_b_ca, batch_size=2048, verbose=0).ravel()
    cc_c, cc_i = fit_platt_calibrator(p_c_ca, y_ec_ca)
    p_c_va = apply_platt_calibrator(m_c.predict(X_b_va, batch_size=2048, verbose=0).ravel(), cc_c, cc_i)
    thr_c, _ = select_threshold_val(y_ec_va, p_c_va)
    p_c_te = apply_platt_calibrator(m_c.predict(X_b_te, batch_size=2048, verbose=0).ravel(), cc_c, cc_i)
    results["experimentos"]["C_combinado_cw_platt"] = {
        "umbral_val": thr_c,
        "val_mes10": compute_metrics(y_ec_va, p_c_va, thr_c),
        "test_ec_mes11_12": compute_metrics(y_ec_te, p_c_te, thr_c),
    }
    print("C val_mes10:", {k: round(v, 4) for k, v in results["experimentos"]["C_combinado_cw_platt"]["val_mes10"].items() if isinstance(v, float)})

    # Experimento D: Ensamble pequeño de 3 MLPs sobre B (semillas 42, 101, 2026)
    m_b2 = train_mlp_model(X_b_tr, y_b_tr, X_b_ca, y_ec_ca, seed=101, use_cw=False)
    m_b3 = train_mlp_model(X_b_tr, y_b_tr, X_b_ca, y_ec_ca, seed=2026, use_cw=False)
    p_ens_ca = (p_b_ca + m_b2.predict(X_b_ca, batch_size=2048, verbose=0).ravel() + m_b3.predict(X_b_ca, batch_size=2048, verbose=0).ravel()) / 3.0
    ec_c, ec_i = fit_platt_calibrator(p_ens_ca, y_ec_ca)
    p_ens_va_raw = (m_b.predict(X_b_va, batch_size=2048, verbose=0).ravel() + m_b2.predict(X_b_va, batch_size=2048, verbose=0).ravel() + m_b3.predict(X_b_va, batch_size=2048, verbose=0).ravel()) / 3.0
    p_ens_va = apply_platt_calibrator(p_ens_va_raw, ec_c, ec_i)
    thr_d, _ = select_threshold_val(y_ec_va, p_ens_va)
    p_ens_te_raw = (m_b.predict(X_b_te, batch_size=2048, verbose=0).ravel() + m_b2.predict(X_b_te, batch_size=2048, verbose=0).ravel() + m_b3.predict(X_b_te, batch_size=2048, verbose=0).ravel()) / 3.0
    p_ens_te = apply_platt_calibrator(p_ens_te_raw, ec_c, ec_i)
    results["experimentos"]["D_ensamble_3mlp_comb"] = {
        "umbral_val": thr_d,
        "val_mes10": compute_metrics(y_ec_va, p_ens_va, thr_d),
        "test_ec_mes11_12": compute_metrics(y_ec_te, p_ens_te, thr_d),
    }
    print("D val_mes10:", {k: round(v, 4) for k, v in results["experimentos"]["D_ensamble_3mlp_comb"]["val_mes10"].items() if isinstance(v, float)})

    with open("artifacts/results/experimentos_v4.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("Experimentos guardados en artifacts/results/experimentos_v4.json")


if __name__ == "__main__":
    run_experiments()
