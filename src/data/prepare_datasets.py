"""Pipeline de armonización de SINASC (Brasil 2024), CDC/NCHS (EE. UU. 2024) e INEC (Ecuador, si está disponible)."""

import json
import os
import zipfile
from collections import Counter
import numpy as np
import pandas as pd
import zipfile_deflate64  # noqa: F401 - habilita Deflate64 en zipfile

from src.schema import FEATURE_COLUMNS, TARGET_COL

RANDOM_SEED = 42
MAX_ROWS_PER_COUNTRY = 250_000


def _iter_json_array(file_obj, chunk_size=1024 * 1024):
    decoder = json.JSONDecoder()
    buf = ""
    in_array = False
    while True:
        chunk = file_obj.read(chunk_size)
        if not chunk:
            break
        buf += chunk.decode("utf-8", errors="replace")
        pos = 0
        if not in_array:
            idx = buf.find("[")
            if idx == -1:
                buf = ""
                continue
            pos = idx + 1
            in_array = True
        while True:
            while pos < len(buf) and buf[pos] in " \t\r\n,":
                pos += 1
            if pos >= len(buf):
                buf = ""
                break
            if buf[pos] == "]":
                return
            try:
                obj, next_pos = decoder.raw_decode(buf, pos)
                yield obj
                pos = next_pos
            except json.JSONDecodeError:
                buf = buf[pos:]
                break


def _safe_int(val, min_v=None, max_v=None, unknown_vals=(99, 999)):
    if val is None:
        return np.nan
    s = str(val).strip()
    if not s or not s.isdigit():
        return np.nan
    v = int(s)
    if v in unknown_vals:
        return np.nan
    if min_v is not None and v < min_v:
        return np.nan
    if max_v is not None and v > max_v:
        return np.nan
    return float(v)


def _map_sinasc_row(row):
    sg = _safe_int(row.get("SEMAGESTAC"), 20, 45)
    if np.isnan(sg):
        return None
    target = 1 if sg < 37 else 0

    dtnasc = str(row.get("DTNASC", "")).strip()
    mes = int(dtnasc[2:4]) if len(dtnasc) == 8 and dtnasc[2:4].isdigit() else 0
    if mes < 1 or mes > 12:
        return None

    edad = _safe_int(row.get("IDADEMAE"), 10, 56)
    gest_ant = _safe_int(row.get("QTDGESTANT"), 0, 20)
    part_nor = _safe_int(row.get("QTDPARTNOR"), 0, 20)
    part_ces = _safe_int(row.get("QTDPARTCES"), 0, 20)
    if not np.isnan(part_nor) and not np.isnan(part_ces):
        partos_prev = min(20.0, part_nor + part_ces)
    elif not np.isnan(part_nor):
        partos_prev = part_nor
    elif not np.isnan(part_ces):
        partos_prev = part_ces
    else:
        partos_prev = np.nan

    hijos_vivos = _safe_int(row.get("QTDFILVIVO"), 0, 20)
    perdidas = _safe_int(row.get("QTDFILMORT"), 0, 20)

    est_raw = str(row.get("ESTCIVMAE", "")).strip()
    if est_raw in ("2", "5"):
        estado_civil = 1
    elif est_raw in ("1", "3", "4"):
        estado_civil = 0
    else:
        estado_civil = -1

    esc_raw = str(row.get("ESCMAE2010", "")).strip()
    esc_map = {"0": 0, "1": 0, "2": 1, "3": 2, "4": 3, "5": 4}
    nivel_edu = esc_map.get(esc_raw, -1)

    grav_raw = str(row.get("GRAVIDEZ", "")).strip()
    plur_map = {"1": 1, "2": 2, "3": 3}
    pluralidad = plur_map.get(grav_raw, -1)

    return (
        "BR",
        mes,
        target,
        edad,
        gest_ant,
        partos_prev,
        hijos_vivos,
        perdidas,
        estado_civil,
        nivel_edu,
        pluralidad,
    )


def _map_cdc_line(line):
    oer3 = line[502:503]
    if oer3 == "1":
        target = 1
    elif oer3 == "2":
        target = 0
    else:
        return None

    mm_str = line[12:14]
    mes = int(mm_str) if mm_str.isdigit() else 0
    if mes < 1 or mes > 12:
        return None

    edad = _safe_int(line[74:76], 10, 56)
    plive = _safe_int(line[170:172], 0, 20)
    pdead = _safe_int(line[172:174], 0, 20)
    pterm = _safe_int(line[174:176], 0, 20)

    if not np.isnan(plive) and not np.isnan(pdead):
        partos_prev = min(20.0, plive + pdead)
    else:
        partos_prev = np.nan

    if not np.isnan(partos_prev) and not np.isnan(pterm):
        emb_prev = min(20.0, partos_prev + pterm)
    else:
        emb_prev = np.nan

    if not np.isnan(pdead) and not np.isnan(pterm):
        perdidas = min(20.0, pdead + pterm)
    else:
        perdidas = np.nan

    dmar = line[119:120]
    if dmar == "1":
        estado_civil = 1
    elif dmar == "2":
        estado_civil = 0
    else:
        estado_civil = -1

    meduc = line[123:124]
    meduc_map = {"1": 0, "2": 1, "3": 2, "4": 3, "5": 3, "6": 4, "7": 4, "8": 4}
    nivel_edu = meduc_map.get(meduc, -1)

    dplur = line[453:454]
    plur_map = {"1": 1, "2": 2, "3": 3, "4": 3}
    pluralidad = plur_map.get(dplur, -1)

    return (
        "US",
        mes,
        target,
        edad,
        emb_prev,
        partos_prev,
        plive,
        perdidas,
        estado_civil,
        nivel_edu,
        pluralidad,
    )


def _reservoir_or_stratified_sample(df, max_rows, seed=RANDOM_SEED):
    if len(df) <= max_rows:
        return df
    frac = max_rows / len(df)
    sampled = (
        df.groupby(["mes_nacimiento", TARGET_COL], group_keys=False)
        .sample(frac=frac, random_state=seed)
    )
    if len(sampled) > max_rows:
        sampled = sampled.sample(n=max_rows, random_state=seed)
    return sampled.reset_index(drop=True)


def process_sinasc(zip_path="data/raw/sinasc/SINASC_2024_json.zip"):
    rows = []
    total = 0
    excluded_target = 0
    with zipfile.ZipFile(zip_path) as z:
        with z.open(z.namelist()[0]) as f:
            for raw in _iter_json_array(f):
                total += 1
                mapped = _map_sinasc_row(raw)
                if mapped is None:
                    excluded_target += 1
                else:
                    rows.append(mapped)
                if total % 500_000 == 0:
                    print(f"[SINASC] Leídos {total:,} registros...")
    cols = ["pais", "mes_nacimiento", TARGET_COL] + FEATURE_COLUMNS
    df = pd.DataFrame(rows, columns=cols)
    summary = {
        "total_bruto": total,
        "excluidos_objetivo_o_fecha": excluded_target,
        "validos": len(df),
        "prematuros": int(df[TARGET_COL].sum()),
        "prevalencia": float(df[TARGET_COL].mean()),
    }
    return df, summary


def process_cdc_us(zip_path="data/raw/cdc/Nat2024us.zip"):
    rows = []
    total = 0
    excluded_target = 0
    with zipfile.ZipFile(zip_path) as z:
        with z.open(z.namelist()[0]) as f:
            for raw in f:
                total += 1
                line = raw.decode("utf-8", errors="replace")
                mapped = _map_cdc_line(line)
                if mapped is None:
                    excluded_target += 1
                else:
                    rows.append(mapped)
                if total % 1_000_000 == 0:
                    print(f"[CDC US] Leídos {total:,} registros...")
    cols = ["pais", "mes_nacimiento", TARGET_COL] + FEATURE_COLUMNS
    df = pd.DataFrame(rows, columns=cols)
    summary = {
        "total_bruto": total,
        "excluidos_objetivo_o_fecha": excluded_target,
        "validos": len(df),
        "prematuros": int(df[TARGET_COL].sum()),
        "prevalencia": float(df[TARGET_COL].mean()),
    }
    return df, summary


def run_preparation():
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("evidence", exist_ok=True)

    df_br, sum_br = process_sinasc()
    df_br_s = _reservoir_or_stratified_sample(df_br, MAX_ROWS_PER_COUNTRY)
    del df_br

    df_us, sum_us = process_cdc_us()
    df_us_s = _reservoir_or_stratified_sample(df_us, MAX_ROWS_PER_COUNTRY)
    del df_us

    df_all = pd.concat([df_br_s, df_us_s], ignore_index=True)

    # Partición temporal estricta: meses 1-8 train, 9-10 val, 11-12 test
    df_all["split"] = np.where(
        df_all["mes_nacimiento"] <= 8,
        "train",
        np.where(df_all["mes_nacimiento"] <= 10, "val", "test"),
    )

    out_path = "data/processed/natalidad_armonizada.csv.gz"
    df_all.to_csv(out_path, index=False, compression="gzip")

    split_summary = {}
    for sp in ["train", "val", "test"]:
        sub = df_all[df_all["split"] == sp]
        split_summary[sp] = {
            "filas": int(len(sub)),
            "prematuros": int(sub[TARGET_COL].sum()),
            "prevalencia": float(sub[TARGET_COL].mean()),
            "por_pais": sub["pais"].value_counts().to_dict(),
        }

    full_summary = {
        "fuentes": {"BR_SINASC_2024": sum_br, "US_CDC_2024": sum_us},
        "muestra_balanceada": {
            "max_por_pais": MAX_ROWS_PER_COUNTRY,
            "total_filas": int(len(df_all)),
            "archivo": out_path,
            "particion": "temporal_estricta (mes 1-8=train, 9-10=val, 11-12=test)",
            "splits": split_summary,
        },
        "inec_ecuador_2024": {
            "estado": "bloqueado_acceso_usuario",
            "nota": "Requiere login y aceptacion de terminos en ANDA INEC",
        },
    }
    with open("evidence/resumen_datos_agregados.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, ensure_ascii=False, indent=2)
    print("Preparación completada. Resumen guardado en evidence/resumen_datos_agregados.json")


if __name__ == "__main__":
    run_preparation()
