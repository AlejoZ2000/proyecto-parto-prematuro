"""Línea A (esquema común + Ecuador 2023/2024 + prueba intacta Ecuador 2025) y Línea B (CDC ampliado pre-embarazo)."""

import json
import os
import zipfile
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import zipfile_deflate64  # noqa: F401

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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

from src.inference import load_artifacts, predict_batch_raw  # noqa: E402
from src.schema import FEATURE_COLUMNS, TARGET_COL  # noqa: E402
from src.training.train_and_eval import (  # noqa: E402
    apply_platt_calibrator,
    build_mlp,
    build_preprocessor,
    compute_metrics,
    fit_platt_calibrator,
    select_threshold_val,
)

MES_MAP = {
    "Enero": 1, "Febrero": 2, "Marzo": 3, "Abril": 4, "Mayo": 5, "Junio": 6,
    "Julio": 7, "Agosto": 8, "Septiembre": 9, "Octubre": 10, "Noviembre": 11, "Diciembre": 12,
}


def _parse_inec_df(raw, is_2025=False):
    sem = pd.to_numeric(raw["sem_gest"], errors="coerce")
    valid = (sem >= 22) & (sem <= 42)
    raw = raw.loc[valid].copy()
    sem = sem.loc[valid]

    df = pd.DataFrame(index=raw.index)
    df["mes_nacimiento"] = raw["mes_nac"].str.strip().map(MES_MAP).fillna(0).astype(int)
    df[TARGET_COL] = (sem < 37).astype(int)

    if is_2025:
        edad_s = raw["edad_mad_r"].str.strip().replace({"<=12": "12", "13 - 14": "13.5", "15 - 17": "16"})
        df["edad_madre"] = pd.to_numeric(edad_s, errors="coerce").where(lambda s: (s >= 10) & (s <= 56))
    else:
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
        "Ninguno": 0, "Centro de alfabetización": 0, "Primaria": 0,
        "Educación Básica": 1, "Secundaria": 1,
        "Educación Media / Bachillerato": 2,
        "Superior no universitario": 3,
        "Superior universitario": 4, "Postgrado": 4,
    }
    df["nivel_educacion"] = raw["niv_inst"].str.strip().map(niv_map).fillna(-1).astype(int)
    df["pluralidad"] = raw["p_emb"].str.strip().map({"Simple": 1, "Doble": 2, "Triple": 3, "Cuádruple": 3}).fillna(-1).astype(int)
    return df.reset_index(drop=True)


def select_threshold_for_recall(y_val, y_prob_val, target_recall=0.25):
    best_thr = 0.05
    best_f1 = -1.0
    for thr in np.linspace(0.03, 0.50, 95):
        y_pred = (y_prob_val >= thr).astype(int)
        rec = recall_score(y_val, y_pred, zero_division=0)
        if rec >= target_recall:
            f1 = f1_score(y_val, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(round(thr, 3))
    return best_thr


def train_mlp(X_tr, y_tr, X_ca, y_ca, seed=42):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    m = build_mlp(X_tr.shape[1], lr=8e-4)
    es = tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=4, restore_best_weights=True)
    m.fit(X_tr, y_tr, validation_data=(X_ca, y_ca), epochs=20, batch_size=1024, callbacks=[es], verbose=0)
    return m


def run_line_a():
    print("=== LINEA A: Ecuador 2023+2024 vs Combinado, prueba intacta Ecuador 2025 ===")
    raw23 = pd.read_csv("data/raw/inec/inec_nacidosvivos_2023.csv", sep=";", dtype=str, low_memory=False)
    ec23 = _parse_inec_df(raw23, is_2025=False)
    del raw23

    with zipfile.ZipFile("data/raw/inec/DATOS_ABIERTOS_ENV_2024.zip") as z:
        with z.open("DATOS ABIERTOS ENV 2024_/ENV_2024.csv") as f:
            raw24 = pd.read_csv(f, sep=";", dtype=str, low_memory=False)
    ec24 = _parse_inec_df(raw24, is_2025=False)
    del raw24

    with zipfile.ZipFile("data/raw/inec/Datos_abiertos_ENV_EDF_2025.zip") as z:
        with z.open("env_2025/ENV_2025.csv") as f:
            raw25 = pd.read_csv(f, sep=";", dtype=str, low_memory=False)
    ec25 = _parse_inec_df(raw25, is_2025=True)
    del raw25

    ec_tr = pd.concat([ec23, ec24[ec24["mes_nacimiento"] <= 8]], ignore_index=True)
    ec_ca = ec24[ec24["mes_nacimiento"] == 9].reset_index(drop=True)
    ec_va = ec24[ec24["mes_nacimiento"] == 10].reset_index(drop=True)
    ec_te24 = ec24[ec24["mes_nacimiento"] >= 11].reset_index(drop=True)

    y_tr, y_ca, y_va = ec_tr[TARGET_COL].values, ec_ca[TARGET_COL].values, ec_va[TARGET_COL].values
    y_25 = ec25[TARGET_COL].values

    # A0: v3.0.0-dl actual sobre val_ec y ec25 intacto
    bundle_v3 = load_artifacts()
    _, p_v3_va = predict_batch_raw(ec_va[FEATURE_COLUMNS], bundle_v3)
    _, p_v3_25 = predict_batch_raw(ec25[FEATURE_COLUMNS], bundle_v3)
    thr_v3 = bundle_v3["threshold"]

    # A1: MLP solo Ecuador 2023 + 2024 (mes 1-8)
    prep_ec = build_preprocessor()
    X_ec_tr = prep_ec.fit_transform(ec_tr[FEATURE_COLUMNS]).astype(np.float32)
    X_ec_ca = prep_ec.transform(ec_ca[FEATURE_COLUMNS]).astype(np.float32)
    X_ec_va = prep_ec.transform(ec_va[FEATURE_COLUMNS]).astype(np.float32)
    X_ec_25 = prep_ec.transform(ec25[FEATURE_COLUMNS]).astype(np.float32)

    m_ec = train_mlp(X_ec_tr, y_tr, X_ec_ca, y_ca)
    p_ec_va = m_ec.predict(X_ec_va, batch_size=2048, verbose=0).ravel()
    thr_ec_f1, _ = select_threshold_val(y_va, p_ec_va)
    thr_ec_r25 = select_threshold_for_recall(y_va, p_ec_va, 0.25)
    p_ec_25 = m_ec.predict(X_ec_25, batch_size=2048, verbose=0).ravel()

    # A2: Combinado Intl (BR+US) + EC 2023+2024
    df_intl = pd.read_csv("data/processed/natalidad_armonizada.csv.gz")
    intl_tr = df_intl[df_intl["split"] == "train"].reset_index(drop=True)
    comb_tr = pd.concat([intl_tr[FEATURE_COLUMNS + [TARGET_COL]], ec_tr[FEATURE_COLUMNS + [TARGET_COL]]], ignore_index=True)

    prep_comb = build_preprocessor()
    X_cb_tr = prep_comb.fit_transform(comb_tr[FEATURE_COLUMNS]).astype(np.float32)
    y_cb_tr = comb_tr[TARGET_COL].values
    X_cb_ca = prep_comb.transform(ec_ca[FEATURE_COLUMNS]).astype(np.float32)
    X_cb_va = prep_comb.transform(ec_va[FEATURE_COLUMNS]).astype(np.float32)
    X_cb_25 = prep_comb.transform(ec25[FEATURE_COLUMNS]).astype(np.float32)

    m_cb = train_mlp(X_cb_tr, y_cb_tr, X_cb_ca, y_ca)
    p_cb_ca = m_cb.predict(X_cb_ca, batch_size=2048, verbose=0).ravel()
    cal_c, cal_i = fit_platt_calibrator(p_cb_ca, y_ca)
    p_cb_va = apply_platt_calibrator(m_cb.predict(X_cb_va, batch_size=2048, verbose=0).ravel(), cal_c, cal_i)
    thr_cb_f1, _ = select_threshold_val(y_va, p_cb_va)
    thr_cb_r25 = select_threshold_for_recall(y_va, p_cb_va, 0.25)
    p_cb_25 = apply_platt_calibrator(m_cb.predict(X_cb_25, batch_size=2048, verbose=0).ravel(), cal_c, cal_i)

    return {
        "conteos": {
            "ec23_validos": int(len(ec23)),
            "ec24_validos": int(len(ec24)),
            "ec25_intacto_validos": int(len(ec25)),
            "ec25_prevalencia": float(np.mean(y_25)),
            "train_ec_23_24": int(len(ec_tr)),
            "train_comb": int(len(comb_tr)),
        },
        "v3_actual_en_ec25_intacto": compute_metrics(y_25, p_v3_25, thr_v3),
        "A_ec_23_24": {
            "umbral_f1": thr_ec_f1,
            "umbral_recall25": thr_ec_r25,
            "val_ec24_mes10_f1": compute_metrics(y_va, p_ec_va, thr_ec_f1),
            "test_ec25_intacto_f1": compute_metrics(y_25, p_ec_25, thr_ec_f1),
            "test_ec25_intacto_r25": compute_metrics(y_25, p_ec_25, thr_ec_r25),
        },
        "A_comb_23_24_platt": {
            "umbral_f1": thr_cb_f1,
            "umbral_recall25": thr_cb_r25,
            "val_ec24_mes10_f1": compute_metrics(y_va, p_cb_va, thr_cb_f1),
            "test_ec25_intacto_f1": compute_metrics(y_25, p_cb_25, thr_cb_f1),
            "test_ec25_intacto_r25": compute_metrics(y_25, p_cb_25, thr_cb_r25),
        },
    }


def _yn(ch):
    return 1 if ch == "Y" else (0 if ch == "N" else -1)


def run_line_b():
    print("=== LINEA B: CDC ampliado (8 comunes vs 16 pre-embarazo en Nat2024us) ===")
    rows = []
    max_n = 250_000
    with zipfile.ZipFile("data/raw/cdc/Nat2024us.zip") as z:
        with z.open(z.namelist()[0]) as f:
            for i, raw in enumerate(f):
                if i % 14 != 0:
                    continue
                line = raw.decode("utf-8", errors="replace")
                oer3 = line[502:503]
                if oer3 not in ("1", "2"):
                    continue
                target = 1 if oer3 == "1" else 0
                mm = int(line[12:14]) if line[12:14].isdigit() else 0
                if mm < 1 or mm > 12:
                    continue

                def _si(s, lo, hi):
                    s = s.strip()
                    if not s.isdigit(): return np.nan
                    v = int(s)
                    return float(v) if lo <= v <= hi else np.nan

                edad = _si(line[74:76], 10, 56)
                plive = _si(line[170:172], 0, 20)
                pdead = _si(line[172:174], 0, 20)
                pterm = _si(line[174:176], 0, 20)
                partos = min(20.0, plive + pdead) if not (np.isnan(plive) or np.isnan(pdead)) else np.nan
                emb = min(20.0, partos + pterm) if not (np.isnan(partos) or np.isnan(pterm)) else np.nan
                perd = min(20.0, pdead + pterm) if not (np.isnan(pdead) or np.isnan(pterm)) else np.nan
                dmar = 1 if line[119:120] == "1" else (0 if line[119:120] == "2" else -1)
                meduc = {"1": 0, "2": 1, "3": 2, "4": 3, "5": 3, "6": 4, "7": 4, "8": 4}.get(line[123:124], -1)
                dplur = {"1": 1, "2": 2, "3": 3, "4": 3}.get(line[453:454], -1)

                # Variables pre-embarazo exclusivas CDC
                rf_ppterm = _yn(line[317:318])
                rf_pdiab = _yn(line[312:313])
                rf_phype = _yn(line[314:315])
                rf_inftr = _yn(line[324:325])
                rf_cesarn = _si(line[331:333], 0, 20)
                bmi_s = line[282:286].strip()
                try:
                    bmi_v = float(bmi_s)
                    bmi = bmi_v if 13.0 <= bmi_v <= 69.9 else np.nan
                except ValueError:
                    bmi = np.nan
                cig0_r = int(line[260:261]) if line[260:261] in ("0", "1", "2", "3", "4", "5") else -1
                ilp_s = line[216:218].strip()
                ilp_r11 = int(ilp_s) if ilp_s in ("00", "01", "02", "03", "04", "05", "06", "07", "08", "88") else -1

                rows.append((
                    mm, target, edad, emb, partos, plive, perd, dmar, meduc, dplur,
                    rf_ppterm, rf_pdiab, rf_phype, rf_inftr, rf_cesarn, bmi, cig0_r, ilp_r11
                ))
                if len(rows) >= max_n:
                    break

    ext_num = ["rf_cesarn", "bmi"]
    ext_cat = ["rf_ppterm", "rf_pdiab", "rf_phype", "rf_inftr", "cig0_r", "ilp_r11"]
    cols = ["mes_nacimiento", TARGET_COL] + FEATURE_COLUMNS + ["rf_ppterm", "rf_pdiab", "rf_phype", "rf_inftr", "rf_cesarn", "bmi", "cig0_r", "ilp_r11"]
    df = pd.DataFrame(rows, columns=cols)

    tr = df[df["mes_nacimiento"] <= 8].reset_index(drop=True)
    ca = df[df["mes_nacimiento"] == 9].reset_index(drop=True)
    va = df[df["mes_nacimiento"] == 10].reset_index(drop=True)
    te = df[df["mes_nacimiento"] >= 11].reset_index(drop=True)
    y_tr, y_ca, y_va, y_te = tr[TARGET_COL].values, ca[TARGET_COL].values, va[TARGET_COL].values, te[TARGET_COL].values

    # B0: CDC solo 8 columnas comunes
    prep0 = build_preprocessor()
    X0_tr = prep0.fit_transform(tr[FEATURE_COLUMNS]).astype(np.float32)
    X0_ca = prep0.transform(ca[FEATURE_COLUMNS]).astype(np.float32)
    X0_va = prep0.transform(va[FEATURE_COLUMNS]).astype(np.float32)
    X0_te = prep0.transform(te[FEATURE_COLUMNS]).astype(np.float32)
    m0 = train_mlp(X0_tr, y_tr, X0_ca, y_ca)
    p0_va = m0.predict(X0_va, batch_size=2048, verbose=0).ravel()
    thr0, _ = select_threshold_val(y_va, p0_va)
    p0_te = m0.predict(X0_te, batch_size=2048, verbose=0).ravel()

    # B1: CDC ampliado (8 comunes + 8 pre-embarazo CDC)
    prep_base = build_preprocessor()
    X0_tr_b = prep_base.fit_transform(tr[FEATURE_COLUMNS]).astype(np.float32)
    X0_ca_b = prep_base.transform(ca[FEATURE_COLUMNS]).astype(np.float32)
    X0_va_b = prep_base.transform(va[FEATURE_COLUMNS]).astype(np.float32)
    X0_te_b = prep_base.transform(te[FEATURE_COLUMNS]).astype(np.float32)

    ct_ext = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ext_num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ext_cat),
    ])
    Xe_tr = np.hstack([X0_tr_b, ct_ext.fit_transform(tr[ext_num + ext_cat]).astype(np.float32)])
    Xe_ca = np.hstack([X0_ca_b, ct_ext.transform(ca[ext_num + ext_cat]).astype(np.float32)])
    Xe_va = np.hstack([X0_va_b, ct_ext.transform(va[ext_num + ext_cat]).astype(np.float32)])
    Xe_te = np.hstack([X0_te_b, ct_ext.transform(te[ext_num + ext_cat]).astype(np.float32)])

    m1 = train_mlp(Xe_tr, y_tr, Xe_ca, y_ca)
    p1_va = m1.predict(Xe_va, batch_size=2048, verbose=0).ravel()
    thr1, _ = select_threshold_val(y_va, p1_va)
    p1_te = m1.predict(Xe_te, batch_size=2048, verbose=0).ravel()

    return {
        "n_total": int(len(df)),
        "splits": {"train": int(len(tr)), "cal_mes9": int(len(ca)), "val_mes10": int(len(va)), "test_mes11_12": int(len(te))},
        "B0_cdc_8cols": {"umbral_val": thr0, "val": compute_metrics(y_va, p0_va, thr0), "test": compute_metrics(y_te, p0_te, thr0)},
        "B1_cdc_16cols_ampliado": {"umbral_val": thr1, "val": compute_metrics(y_va, p1_va, thr1), "test": compute_metrics(y_te, p1_te, thr1)},
    }


if __name__ == "__main__":
    res = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "linea_A": run_line_a(),
        "linea_B": run_line_b(),
    }
    with open("artifacts/results/experimentos_lineas_ab.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("Completado. Guardado en artifacts/results/experimentos_lineas_ab.json")
