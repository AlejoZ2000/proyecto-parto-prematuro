"""Evaluación externa del modelo congelado sobre INEC Ecuador ENV 2024 (sin reentrenar ni ajustar umbral)."""

import json
import zipfile
import numpy as np
import pandas as pd

from src.inference import _predict_mlp_npz, load_artifacts
from src.schema import FEATURE_COLUMNS, TARGET_COL
from src.training.train_and_eval import compute_metrics


def _to_num(series, min_v=None, max_v=None):
    s = pd.to_numeric(series, errors="coerce")
    if min_v is not None:
        s = s.where(s >= min_v, np.nan)
    if max_v is not None:
        s = s.where(s <= max_v, np.nan)
    return s


def load_and_harmonize_inec(zip_path="data/raw/inec/DATOS_ABIERTOS_ENV_2024.zip"):
    with zipfile.ZipFile(zip_path) as z:
        csv_name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(csv_name) as f:
            raw = pd.read_csv(f, sep=";", dtype=str, low_memory=False)

    total_bruto = len(raw)
    sem = _to_num(raw["sem_gest"], 22, 42)
    valid_mask = sem.notna()
    raw = raw.loc[valid_mask].copy()
    sem = sem.loc[valid_mask]

    df = pd.DataFrame(index=raw.index)
    df[TARGET_COL] = (sem < 37).astype(int)
    df["edad_madre"] = _to_num(raw["edad_mad"], 10, 56)

    num_emb = _to_num(raw["num_emb"], 1, 25)
    num_par = _to_num(raw["num_par"], 1, 25)
    hij_viv = _to_num(raw["hij_viv"], 1, 25)
    hij_vivm = _to_num(raw["hij_vivm"], 0, 20)
    hij_nacm = _to_num(raw["hij_nacm"], 0, 20)

    plur_map = {
        "Simple": 1,
        "Doble": 2,
        "Triple": 3,
        "Cuádruple": 3,
    }
    plur_exact_map = {
        "Simple": 1,
        "Doble": 2,
        "Triple": 3,
        "Cuádruple": 4,
    }
    plur_exact = raw["p_emb"].str.strip().map(plur_exact_map).fillna(1).astype(float)

    df["embarazos_previos"] = np.clip(num_emb - 1, 0, 20)
    df["partos_previos"] = np.clip(num_par - 1, 0, 20)
    df["hijos_vivos_previos"] = np.clip(hij_viv - plur_exact, 0, 20)
    df["perdidas_previas"] = np.clip(hij_vivm + hij_nacm, 0, 20)

    est_map = {
        "Casada": 1,
        "Unida": 1,
        "Unión de hecho": 1,
        "Soltera": 0,
        "Divorciada": 0,
        "Viuda": 0,
        "Separada": 0,
    }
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
    df["pluralidad"] = raw["p_emb"].str.strip().map(plur_map).fillna(-1).astype(int)

    return df.reset_index(drop=True), total_bruto


def run_ecuador_evaluation():
    bundle = load_artifacts()
    contract = bundle["contract"]
    threshold = bundle["threshold"]

    df_ec, total_bruto = load_and_harmonize_inec()
    X_ec = bundle["preprocessor"].transform(df_ec[FEATURE_COLUMNS]).astype(np.float32)
    y_ec = df_ec[TARGET_COL].values

    if bundle["backend"] == "mlp_npz":
        probs_ec = _predict_mlp_npz(X_ec, bundle["model"])
    elif bundle["backend"] == "keras":
        probs_ec = bundle["model"].predict(X_ec, batch_size=2048, verbose=0).ravel()
    else:
        probs_ec = bundle["model"].predict_proba(X_ec)[:, 1]

    metrics_ec = compute_metrics(y_ec, probs_ec, threshold)
    metrics_ec["total_bruto"] = int(total_bruto)
    metrics_ec["excluidos_sin_sem_gest"] = int(total_bruto - len(df_ec))

    contract["prueba_ecuador_externa"] = "INEC Ecuador ENV 2024 (reevaluacion exploratoria)"
    contract["metricas"]["ecuador_externa"] = metrics_ec

    with open("artifacts/results/resultados.json", "w", encoding="utf-8") as f:
        json.dump(contract, f, ensure_ascii=False, indent=2)

    print("Evaluación externa Ecuador completada:")
    print(json.dumps(metrics_ec, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_ecuador_evaluation()
