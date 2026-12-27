"""Aplicación web Streamlit para evaluación experimental de riesgo de parto prematuro."""

import base64
import io
import os
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)

from src.cdc_clinical import (
    CDC_CURVES_PATH,
    CDC_NUMERIC_CONSTRAINTS,
    CIG0_LABELS,
    ILP_R11_LABELS,
    YN_UNK_LABELS,
    build_cdc_synthetic_template,
    load_cdc_artifacts,
    load_cdc_contract,
    predict_cdc_batch,
    validate_cdc_df,
)
from src.inference import (
    MAX_CSV_BYTES,
    MAX_CSV_ROWS,
    load_artifacts,
    load_results_contract,
    predict_batch,
    predict_batch_raw,
    validate_and_prepare_df,
)
from src.schema import (
    ESTADO_CIVIL_LABELS,
    FEATURE_COLUMNS,
    FEATURE_CONSTRAINTS,
    NIVEL_EDUCACION_LABELS,
    PLURALIDAD_LABELS,
    TARGET_COL,
)

MAX_CSV_ROWS = 50_000

st.set_page_config(
    page_title="Riesgo de Parto Prematuro - Prototipo Académico",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def get_model_bundle():
    return load_artifacts()


@st.cache_resource
def get_cdc_bundle():
    return load_cdc_artifacts()


def format_metric(val):
    if val is None:
        return "No disponible"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def render_confusion_matrix(cm, title="Matriz de confusión"):
    if not cm or len(cm) != 2:
        st.info("Matriz de confusión no disponible.")
        return
    df_cm = pd.DataFrame(
        cm,
        index=["Real: A término (>=37 sem)", "Real: Prematuro (<37 sem)"],
        columns=["Predicho: A término", "Predicho: Prematuro"],
    )
    st.caption(f"{title} — Clase positiva: Prematuro (<37 semanas)")
    st.table(df_cm)


def render_png_inline(path, caption):
    if not path or not os.path.exists(path):
        st.info(f"{caption}: archivo no disponible.")
        return
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    st.markdown(
        f"""
        <figure style="margin:0;">
            <img src="data:image/png;base64,{b64}" alt="{caption}" style="width:100%; height:auto; border-radius:6px;" />
            <figcaption style="font-size:0.85rem; color:#666; margin-top:4px;">{caption}</figcaption>
        </figure>
        """,
        unsafe_allow_html=True,
    )


def build_synthetic_template():
    return pd.DataFrame(
        [
            {
                "edad_madre": 26,
                "embarazos_previos": 1,
                "partos_previos": 1,
                "hijos_vivos_previos": 1,
                "perdidas_previas": 0,
                "estado_civil": 1,
                "nivel_educacion": 2,
                "pluralidad": 1,
            },
            {
                "edad_madre": 39,
                "embarazos_previos": 3,
                "partos_previos": 1,
                "hijos_vivos_previos": 1,
                "perdidas_previas": 2,
                "estado_civil": 0,
                "nivel_educacion": 1,
                "pluralidad": 2,
            },
        ]
    )


def main():
    st.markdown("""
        <style>
        .stApp { background: #f4f7f9; color: #163245; }
        .block-container { max-width: 1180px; padding-top: 1.8rem; padding-bottom: 3.5rem; }
        .hero { background: linear-gradient(125deg, #103a4d, #1f6b70); border-radius: 18px;
                padding: 1.9rem 2.2rem; color: white; margin-bottom: 1rem;
                box-shadow: 0 8px 24px rgba(16, 58, 77, 0.12); }
        .hero h1 { color: white; font-size: clamp(1.7rem, 3.8vw, 2.55rem); margin: .35rem 0; padding: 0; font-weight: 700; }
        .hero p { color: #e2f2f0; margin: .45rem 0 0; max-width: 780px; font-size: 1.02rem; line-height: 1.5; }
        .eyebrow { color: #a7e3d8; font-size: .75rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
        .scope-banner { background: #e8f3f3; border-left: 4px solid #1b6f6a; border-radius: 10px;
                        padding: .85rem 1.1rem; margin-bottom: 1.1rem; color: #173c4a; font-size: .94rem; line-height: 1.45; }
        .stTabs [data-baseweb="tab-list"] { gap: .45rem; border-bottom: 2px solid #d2e2e6; flex-wrap: wrap; }
        .stTabs [data-baseweb="tab"] { padding: .7rem 1.05rem; font-weight: 600; white-space: normal;
                                       height: auto; min-height: 2.85rem; border-radius: 10px 10px 0 0;
                                       color: #3a5a68; background: transparent; }
        .stTabs [aria-selected="true"] { color: #0e5852 !important; background: #e3f1ef !important;
                                         border-bottom: 3px solid #146d68 !important; }
        div[data-testid="stMetric"] { background: white; border: 1px solid #d8e7e7; border-radius: 14px;
                                      padding: .95rem 1rem; height: auto; box-shadow: 0 2px 8px rgba(18, 61, 80, 0.04); }
        div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] > div,
        div[data-testid="stMetricLabel"] p { white-space: normal !important; overflow-wrap: anywhere; overflow: visible !important; text-overflow: clip !important; }
        div[data-testid="stMetricValue"] { font-size: clamp(1.3rem, 2.3vw, 1.9rem); line-height: 1.25; color: #103a4d; }
        div[data-testid="stMarkdownContainer"] code { white-space: normal; overflow-wrap: anywhere; }
        div[data-testid="stFormSubmitButton"] button { background: #146d68; color: white; border: 0; font-weight: 600; padding: .55rem 1.2rem; }
        div[data-testid="stFormSubmitButton"] button:hover { background: #0d5551; color: white; }
        div[data-testid="stForm"] { background: white; border: 1px solid #d8e7e7; border-radius: 16px;
                                    padding: 1.35rem; box-shadow: 0 2px 10px rgba(18, 61, 80, 0.04); }
        div[data-testid="stTable"] { overflow-x: auto; }
        .stButton button, .stDownloadButton button, .stFormSubmitButton button { border-radius: 9px; }
        @media (max-width: 640px) {
            .block-container { padding-top: .9rem; padding-left: .8rem; padding-right: .8rem; }
            .hero { padding: 1.3rem; border-radius: 14px; }
            .stTabs [data-baseweb="tab"] { padding: .55rem .75rem; font-size: .9rem; }
            .stButton button, .stDownloadButton button, .stFormSubmitButton button { width: 100%; }
        }
        </style>
        <div class="hero"><div class="eyebrow">Proyecto académico · Deep Learning 2</div>
        <h1>Parto prematuro: exploración y predicción</h1>
        <p>Prototipo académico retrospectivo para analizar factores maternos y obstétricos asociados al parto prematuro (&lt;37 semanas).</p></div>
        <div class="scope-banner"><strong>Alcance académico:</strong> No es una herramienta clínica ni proporciona diagnósticos.
        El modelo principal (<strong>v3.0.0-dl</strong>, 8 variables) cuenta con evaluación exploratoria en Ecuador; la pestaña <strong>CDC-B</strong> (16 variables) corresponde a una demostración internacional con datos de EE. UU. y ejemplos sintéticos.</div>
        """, unsafe_allow_html=True)

    try:
        bundle = get_model_bundle()
        contract = bundle["contract"]
    except Exception as exc:
        st.error(f"Resultados y artefactos del modelo no disponibles: {exc}")
        contract = load_results_contract()
        if contract is None:
            st.warning("Resultados no disponibles. Ejecute el entrenamiento antes de iniciar la aplicación.")
        return

    tab_ind, tab_csv, tab_res, tab_cdc = st.tabs(
        [
            "Evaluación individual",
            "Evaluación por lote (CSV)",
            "Resultados del modelo",
            "Demostración clínica internacional (CDC)",
        ]
    )

    with tab_ind:
        st.subheader("Evaluar un caso")
        st.write("Introduzca los datos solicitados y calcule una estimación experimental. Para una demostración, puede cargar un ejemplo sintético.")
        st.info("Use únicamente datos sintéticos o públicos autorizados; no introduzca información personal de salud.")
        st.caption(
            f"Modelo activo: `{contract['modelo_seleccionado']}` (v{bundle['version']}) | "
            f"Umbral de validación: `{bundle['threshold']:.3f}`"
        )

        if "demo_loaded" not in st.session_state:
            st.session_state.demo_loaded = False

        if st.button("Cargar ejemplo sintético de demostración"):
            st.session_state.demo_loaded = True

        with st.form("form_individual"):
            st.markdown("**Datos y antecedentes**")
            st.caption("Los antecedentes se refieren a embarazos anteriores, no al embarazo actual.")
            col1, col2 = st.columns(2)
            with col1:
                edad_madre = st.number_input(
                    "Edad materna (años)",
                    min_value=FEATURE_CONSTRAINTS["edad_madre"]["min"],
                    max_value=FEATURE_CONSTRAINTS["edad_madre"]["max"],
                    value=38 if st.session_state.demo_loaded else FEATURE_CONSTRAINTS["edad_madre"]["default"],
                    step=1,
                )
                embarazos_previos = st.number_input(
                    "Embarazos previos (anteriores al actual)",
                    min_value=FEATURE_CONSTRAINTS["embarazos_previos"]["min"],
                    max_value=FEATURE_CONSTRAINTS["embarazos_previos"]["max"],
                    value=3 if st.session_state.demo_loaded else 1,
                    step=1,
                )
                partos_previos = st.number_input(
                    "Partos previos (anteriores al actual)",
                    min_value=FEATURE_CONSTRAINTS["partos_previos"]["min"],
                    max_value=FEATURE_CONSTRAINTS["partos_previos"]["max"],
                    value=1,
                    step=1,
                )
                hijos_vivos_previos = st.number_input(
                    "Hijos vivos previos",
                    min_value=FEATURE_CONSTRAINTS["hijos_vivos_previos"]["min"],
                    max_value=FEATURE_CONSTRAINTS["hijos_vivos_previos"]["max"],
                    value=1,
                    step=1,
                )
            with col2:
                perdidas_previas = st.number_input(
                    "Pérdidas previas (abortos / mortinatos / fallecidos)",
                    min_value=FEATURE_CONSTRAINTS["perdidas_previas"]["min"],
                    max_value=FEATURE_CONSTRAINTS["perdidas_previas"]["max"],
                    value=2 if st.session_state.demo_loaded else 0,
                    step=1,
                )
                estado_civil = st.selectbox(
                    "Estado civil / conyugal",
                    options=list(ESTADO_CIVIL_LABELS.keys()),
                    format_func=lambda k: f"{k}: {ESTADO_CIVIL_LABELS[k]}",
                )
                nivel_educacion = st.selectbox(
                    "Nivel educativo alcanzado",
                    options=list(NIVEL_EDUCACION_LABELS.keys()),
                    index=2,
                    format_func=lambda k: f"{k}: {NIVEL_EDUCACION_LABELS[k]}",
                )
                pluralidad = st.selectbox(
                    "Pluralidad del embarazo actual",
                    options=list(PLURALIDAD_LABELS.keys()),
                    index=1 if st.session_state.demo_loaded else 0,
                    format_func=lambda k: f"{k}: {PLURALIDAD_LABELS[k]}",
                )

            submitted = st.form_submit_button("Calcular estimación experimental")

        if submitted:
            row_df = pd.DataFrame(
                [
                    {
                        "edad_madre": edad_madre,
                        "embarazos_previos": embarazos_previos,
                        "partos_previos": partos_previos,
                        "hijos_vivos_previos": hijos_vivos_previos,
                        "perdidas_previas": perdidas_previas,
                        "estado_civil": estado_civil,
                        "nivel_educacion": nivel_educacion,
                        "pluralidad": pluralidad,
                    }
                ]
            )
            df_val, _, errs = validate_and_prepare_df(row_df)
            if errs:
                for e in errs:
                    st.error(e)
            else:
                res = predict_batch(df_val, bundle).iloc[0]
                st.subheader("Resultado de la estimación")
                st.write("La probabilidad es la salida del modelo; la clasificación se obtiene comparándola con el umbral elegido en validación.")
                m1, m2 = st.columns(2)
                m1.metric("Probabilidad estimada de prematuridad (<37 semanas)", f"{res['probabilidad_prematuro']:.2%}")
                m2.metric("Umbral aplicado", f"{res['umbral_aplicado']:.3f}")
                with st.container(border=True):
                    st.markdown("**Clasificación experimental**")
                    st.subheader(res["etiqueta_experimental"])
                    st.caption(f"Versión del modelo: v{res['modelo_version']}")
                st.info("Salida experimental para análisis académico. No constituye diagnóstico clínico.")

    with tab_csv:
        st.subheader("Evaluar varios casos con un CSV")
        st.write("1. Descargue la plantilla sintética.  2. Complete las filas con el mismo formato.  3. Cargue el archivo y descargue las predicciones.")
        st.info("Los archivos se procesan en memoria. Para la demostración, use datos sintéticos y no incluya información identificable.")
        st.markdown(
            f"Cargue un archivo CSV con las columnas exactas del esquema: `{', '.join(FEATURE_COLUMNS)}`. "
            f"Opcionalmente puede incluir `{TARGET_COL}` (0 o 1) únicamente para evaluación adicional del lote "
            f"(no se utiliza como entrada de predicción). Límite por lote: {MAX_CSV_ROWS:,} filas."
        )

        tpl_df = build_synthetic_template()
        st.download_button(
            label="Descargar plantilla CSV sintética",
            data=tpl_df.to_csv(index=False).encode("utf-8"),
            file_name="plantilla_parto_prematuro_sintetica.csv",
            mime="text/csv",
        )

        with st.expander("Referencia de códigos categóricos"):
            st.write("**estado_civil:**", ESTADO_CIVIL_LABELS)
            st.write("**nivel_educacion:**", NIVEL_EDUCACION_LABELS)
            st.write("**pluralidad:**", PLURALIDAD_LABELS)

        uploaded = st.file_uploader("Seleccionar archivo CSV", type=["csv"])
        if uploaded is not None:
            if getattr(uploaded, "size", 0) > MAX_CSV_BYTES:
                st.error(
                    f"El archivo ({uploaded.size / (1024*1024):.2f} MB) supera el límite permitido de "
                    f"{MAX_CSV_BYTES / (1024*1024):.0f} MB."
                )
                df_in = None
            else:
                try:
                    df_in = pd.read_csv(uploaded, dtype=str, keep_default_na=False)
                except Exception as exc:
                    st.error(f"No se pudo leer el CSV: {exc}")
                    df_in = None

            if df_in is not None:
                if len(df_in) > MAX_CSV_ROWS:
                    st.error(f"El archivo tiene {len(df_in):,} filas y supera el límite de {MAX_CSV_ROWS:,}.")
                else:
                    df_valid, y_true_batch, errs = validate_and_prepare_df(df_in)
                    if errs:
                        for e in errs:
                            st.error(e)
                    else:
                        preds_df, raw_probs_b = predict_batch_raw(df_valid, bundle)
                        st.success(f"Procesadas {len(preds_df):,} filas correctamente en memoria.")
                        st.caption("Vista previa de hasta 50 filas; el archivo descargado contiene todas las predicciones.")
                        st.dataframe(preds_df.head(50), width="stretch")
                        st.caption("Desplace la tabla horizontalmente para ver todas las columnas o consulte una fila completa a continuación.")
                        row_number = st.number_input("Fila de la vista previa", min_value=1, max_value=min(len(preds_df), 50), value=1, step=1)
                        row_detail = preds_df.iloc[row_number - 1].astype(str).rename("Valor").rename_axis("Campo").to_frame()
                        st.table(row_detail)

                        csv_out = preds_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="Descargar resultados en CSV",
                            data=csv_out,
                            file_name="predicciones_experimentales.csv",
                            mime="text/csv",
                        )

                        if y_true_batch is not None:
                            st.divider()
                            st.subheader("Evaluación del lote (etiqueta real provista en CSV)")
                            st.caption("Métricas calculadas con probabilidades sin redondear; evaluación adicional del lote, no es una prueba independiente.")
                            y_prob_b = raw_probs_b
                            y_pred_b = (raw_probs_b >= bundle["threshold"]).astype(int)
                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric("Accuracy lote", f"{accuracy_score(y_true_batch, y_pred_b):.4f}")
                            c2.metric("Recall lote", f"{recall_score(y_true_batch, y_pred_b, zero_division=0):.4f}")
                            c3.metric("Precision lote", f"{precision_score(y_true_batch, y_pred_b, zero_division=0):.4f}")
                            c4.metric("F1 lote", f"{f1_score(y_true_batch, y_pred_b, zero_division=0):.4f}")
                            if len(set(y_true_batch)) == 2:
                                st.write(
                                    f"ROC-AUC lote: `{roc_auc_score(y_true_batch, y_prob_b):.4f}` | "
                                    f"PR-AUC lote: `{average_precision_score(y_true_batch, y_prob_b):.4f}`"
                                )
                            cm_b = confusion_matrix(y_true_batch, y_pred_b, labels=[0, 1]).tolist()
                            render_confusion_matrix(cm_b, title="Matriz de confusión del lote cargado")

    with tab_res:
        st.subheader("Cómo se comportó el modelo")
        st.write("Estos resultados proceden de la ejecución registrada. La validación se usó para seleccionar el modelo y el umbral; las pruebas muestran su desempeño en datos reservados o externos.")
        st.info("La exactitud por sí sola no describe todo el desempeño: el recall indica qué proporción de los casos prematuros reales fue identificada. Las métricas no garantizan un resultado individual.")
        with st.expander("Cómo leer las métricas"):
            st.markdown("""
            - **Accuracy (exactitud):** proporción de clasificaciones correctas.
            - **Recall (sensibilidad):** proporción de casos prematuros reales identificados.
            - **Especificidad:** proporción de casos a término reales identificados correctamente.
            - **Precision:** proporción de predicciones de prematuridad que fueron correctas.
            - **F1:** equilibrio entre precision y recall. **ROC-AUC** y **PR-AUC** resumen la capacidad de discriminación en distintos umbrales.
            - **Brier:** error de las probabilidades estimadas; valores menores indican mejor ajuste.
            """)
        st.markdown("#### Datos de la ejecución")
        cal_info = contract.get("calibracion", {})
        cal_text = cal_info.get("metodo", "No especificada")
        st.markdown(
            f"- **Ejecución:** `{contract['run_id']}` ({contract['fecha']})\n"
            f"- **Modelo seleccionado:** `{contract['modelo_seleccionado']}` ({contract.get('modelo_tipo', 'Deep Learning')}, v{contract['modelo_version']})\n"
            f"- **Referencia científica:** {contract.get('referencia_cientifica', 'N/A')}\n"
            f"- **Calibración:** {cal_text} (validada en desarrollo; no garantiza calibración automática en otros países).\n"
            f"- **Fuentes:** {', '.join(contract['fuentes'])}\n"
            f"- **Partición:** {contract['particion']}\n"
            f"- **Umbral elegido en validación:** `{contract['umbral_validacion']}`"
        )

        st.markdown("#### Comparación de modelos en validación (meses 9-10)")
        st.caption("La selección se basó en PR-AUC. La columna accuracy (0.5) usa un umbral diferente del elegido para las demás métricas indicadas.")
        comp_rows = []
        for m_name, vals in contract.get("comparacion_validacion", {}).items():
            comp_rows.append(
                {
                    "Modelo": m_name,
                    "ROC-AUC": round(vals["roc_auc"], 4),
                    "PR-AUC": round(vals["pr_auc"], 4),
                    "F1 (umbral val)": round(vals["f1_opt_val"], 4),
                    "Umbral": vals["umbral_val"],
                    "Accuracy (0.5)": round(vals["accuracy_05"], 4),
                }
            )
        if comp_rows:
            selected_model = st.selectbox("Modelo para consultar", [row["Modelo"] for row in comp_rows])
            model_row = next(row for row in comp_rows if row["Modelo"] == selected_model)
            st.table(pd.DataFrame({"Métrica": list(model_row.keys())[1:], "Valor": list(model_row.values())[1:]}).set_index("Métrica"))

        st.markdown("#### Desempeño por conjunto")
        metric_rows = []
        labels_map = {
            "train": "Entrenamiento (mes 1-8)",
            "val": "Validación (mes 9-10)",
            "test": "Prueba interna (mes 11-12)",
            "test_BR": "Prueba Brasil (mes 11-12)",
            "test_US": "Prueba EE. UU. (mes 11-12)",
            "ecuador_externa": "Reevaluación exploratoria Ecuador (INEC ENV 2024)",
        }
        for key, label in labels_map.items():
            m = contract["metricas"].get(key)
            if m:
                metric_rows.append(
                    {
                        "Conjunto": label,
                        "N": m["n"],
                        "Prevalencia": round(m["prevalencia"], 4),
                        "Accuracy": round(m["accuracy"], 4),
                        "Recall": round(m["recall"], 4),
                        "Especificidad": round(m["especificidad"], 4) if m["especificidad"] is not None else None,
                        "Precision": round(m["precision"], 4),
                        "F1": round(m["f1"], 4),
                        "ROC-AUC": round(m["roc_auc"], 4),
                        "PR-AUC": round(m["pr_auc"], 4),
                        "Brier": round(m["brier_score"], 4),
                        "Brier ref. (prevalencia)": round(m["brier_referencia_prevalencia"], 4) if "brier_referencia_prevalencia" in m else None,
                        "ECE (10 bins)": round(m["ece_10_bins"], 4) if "ece_10_bins" in m else None,
                    }
                )
        if metric_rows:
            selected_set = st.selectbox("Conjunto para consultar", [row["Conjunto"] for row in metric_rows])
            selected_row = next(row for row in metric_rows if row["Conjunto"] == selected_set)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Accuracy", format_metric(selected_row["Accuracy"]))
            k2.metric("Sensibilidad (Recall)", format_metric(selected_row["Recall"]))
            k3.metric("Precisión", format_metric(selected_row["Precision"]))
            k4.metric("ROC-AUC", format_metric(selected_row["ROC-AUC"]))
            with st.expander("Ver detalle completo de métricas del conjunto"):
                st.table(pd.DataFrame({"Métrica": list(selected_row.keys())[1:], "Valor": [format_metric(value) for value in list(selected_row.values())[1:]]}).set_index("Métrica"))

        if contract["metricas"].get("ecuador_externa") is None:
            st.warning(
                "Prueba externa Ecuador (INEC ENV 2024): No disponible todavía "
                "(requiere descarga manual tras inicio de sesión y aceptación de términos en ANDA INEC)."
            )

        st.markdown("#### Matrices de confusión")
        st.caption("Las filas muestran el resultado real y las columnas la clasificación del modelo. La diagonal contiene los aciertos; las otras celdas muestran errores.")
        with st.container(border=True):
            render_confusion_matrix(
                contract["metricas"]["test"]["matriz_confusion"],
                title="Prueba interna (mes 11-12)",
            )
        with st.container(border=True):
            if contract["metricas"].get("ecuador_externa"):
                render_confusion_matrix(
                    contract["metricas"]["ecuador_externa"]["matriz_confusion"],
                    title="Reevaluación exploratoria Ecuador (INEC ENV 2024)",
                )
            else:
                render_confusion_matrix(
                    contract["metricas"]["val"]["matriz_confusion"],
                    title="Validación (mes 9-10)",
                )

        st.markdown("#### Gráficas de entrenamiento y evaluación")
        st.caption(
            f"Corresponden al modelo `{contract['modelo_seleccionado']}` (v{contract['modelo_version']}, ejecución `{contract['run_id']}`)."
        )
        curvas_p = contract["graficas"].get("curvas_entrenamiento")
        eval_p = contract["graficas"].get("curvas_roc_pr_test")
        st.caption(
            "Modelo v3.0.0-dl (8 variables comunes; cuenta con evaluación exploratoria en Ecuador). "
            "Para la demostración de 16 variables clínicas en EE. UU., consulte la pestaña 'Demostración clínica internacional (CDC)'."
        )
        with st.container(border=True):
            render_png_inline(curvas_p, f"Curvas de pérdida y accuracy durante el entrenamiento ({contract['modelo_seleccionado']}, umbral Keras 0.50)")
        st.caption(
            "Nota: La gráfica muestra la accuracy calculada por época con el umbral por defecto de Keras (0.50, ~0.89), "
            "mientras que la tabla de desempeño evalúa el modelo con el umbral seleccionado en validación (0.15, accuracy 0.8447 en entrenamiento) para mejorar la detección de partos prematuros."
        )
        with st.container(border=True):
            render_png_inline(eval_p, f"Curvas ROC y Precision-Recall en prueba interna ({contract['modelo_seleccionado']})")

    with tab_cdc:
        st.subheader("Demostración clínica internacional (CDC EE. UU., 16 variables)")
        st.warning(
            "Ejemplo sintético para demostración. Modelo entrenado y evaluado con datos de EE. UU. (CDC 2022–2023); "
            "no validado con datos clínicos reales de Ecuador. No es diagnóstico."
        )
        st.write(
            "Este apartado ilustra cómo se introducirían antecedentes clínicos previos al embarazo "
            "(si Ecuador llegara a recopilar variables equivalentes en una fuente clínica autorizada)."
        )

        try:
            cdc_bundle = get_cdc_bundle()
            cdc_contract = cdc_bundle["contract"]
        except Exception as exc:
            st.error(f"Artefactos CDC-B no disponibles: {exc}")
            cdc_bundle = None
            cdc_contract = load_cdc_contract()

        if cdc_bundle is not None:
            st.caption(
                f"Modelo experimental: `{cdc_bundle['version']}` | "
                f"Umbral seleccionado en validación CDC 2023 m5–8: `{cdc_bundle['threshold']:.2f}`"
            )

            if "cdc_demo_case" not in st.session_state:
                st.session_state.cdc_demo_case = "A"

            bcol1, bcol2 = st.columns(2)
            with bcol1:
                if st.button("Cargar caso sintético A (sin antecedentes clínicos)"):
                    st.session_state.cdc_demo_case = "A"
            with bcol2:
                if st.button("Cargar caso sintético B (con antecedentes clínicos)"):
                    st.session_state.cdc_demo_case = "B"

            is_b = st.session_state.cdc_demo_case == "B"
            with st.form("form_cdc_clinical"):
                st.markdown("**1. Variables comunes basales (equivalentes al esquema base)**")
                c1, c2 = st.columns(2)
                with c1:
                    cdc_edad = st.number_input("Edad materna (años)", min_value=10, max_value=56, value=36 if is_b else 27, step=1, key="cdc_edad")
                    cdc_emb = st.number_input("Embarazos previos", min_value=0, max_value=20, value=3 if is_b else 1, step=1, key="cdc_emb")
                    cdc_par = st.number_input("Partos previos", min_value=0, max_value=20, value=2 if is_b else 1, step=1, key="cdc_par")
                    cdc_viv = st.number_input("Hijos vivos previos", min_value=0, max_value=20, value=2 if is_b else 1, step=1, key="cdc_viv")
                with c2:
                    cdc_perd = st.number_input("Pérdidas previas (fallecidos o terminaciones)", min_value=0, max_value=20, value=1 if is_b else 0, step=1, key="cdc_perd")
                    cdc_est = st.selectbox("Estado civil", options=list(ESTADO_CIVIL_LABELS.keys()), index=1 if is_b else 0, format_func=lambda k: f"{k}: {ESTADO_CIVIL_LABELS[k]}", key="cdc_est")
                    cdc_niv = st.selectbox("Nivel educativo", options=list(NIVEL_EDUCACION_LABELS.keys()), index=1 if is_b else 3, format_func=lambda k: f"{k}: {NIVEL_EDUCACION_LABELS[k]}", key="cdc_niv")
                    cdc_plu = st.selectbox("Pluralidad del embarazo actual", options=[1, 2, 3], index=1 if is_b else 0, format_func=lambda k: f"{k}: {PLURALIDAD_LABELS[k]}", key="cdc_plu")

                st.markdown("**2. Antecedentes clínicos previos al embarazo (exclusivos CDC)**")
                c3, c4 = st.columns(2)
                with c3:
                    cdc_ppterm = st.selectbox("Parto prematuro previo (RF_PPTERM)", options=list(YN_UNK_LABELS.keys()), index=1 if is_b else 0, format_func=lambda k: f"{k}: {YN_UNK_LABELS[k]}", key="cdc_ppterm")
                    cdc_pdiab = st.selectbox("Diabetes pregestacional (RF_PDIAB)", options=list(YN_UNK_LABELS.keys()), index=1 if is_b else 0, format_func=lambda k: f"{k}: {YN_UNK_LABELS[k]}", key="cdc_pdiab")
                    cdc_phype = st.selectbox("Hipertensión crónica previa (RF_PHYPE)", options=list(YN_UNK_LABELS.keys()), index=1 if is_b else 0, format_func=lambda k: f"{k}: {YN_UNK_LABELS[k]}", key="cdc_phype")
                    cdc_inftr = st.selectbox("Tratamiento de infertilidad previo (RF_INFTR)", options=list(YN_UNK_LABELS.keys()), index=0, format_func=lambda k: f"{k}: {YN_UNK_LABELS[k]}", key="cdc_inftr")
                with c4:
                    cdc_cesarn = st.number_input("Cesáreas previas (RF_CESARN)", min_value=0, max_value=20, value=1 if is_b else 0, step=1, key="cdc_cesarn")
                    cdc_bmi = st.number_input("IMC pregestacional (kg/m²)", min_value=12.0, max_value=70.0, value=33.0 if is_b else 23.5, step=0.5, key="cdc_bmi")
                    cig_opts = [None] + list(CIG0_LABELS.keys())
                    cdc_cig0 = st.selectbox("Tabaquismo antes del embarazo (CIG0_R)", options=cig_opts, index=3 if is_b else 1, format_func=lambda k: "Desconocido / No informado" if k is None else CIG0_LABELS[k], key="cdc_cig0")
                    ilp_opts = [None] + list(ILP_R11_LABELS.keys())
                    cdc_ilp = st.selectbox("Intervalo desde último embarazo (ILP_R11)", options=ilp_opts, index=2 if is_b else 4, format_func=lambda k: "No aplica (primer embarazo) / Desconocido" if k is None else ILP_R11_LABELS[k], key="cdc_ilp")

                submitted_cdc = st.form_submit_button("Calcular puntuación experimental (CDC-B)", type="primary")

            if submitted_cdc:
                row_cdc = pd.DataFrame(
                    [
                        {
                            "edad_madre": float(cdc_edad),
                            "embarazos_previos": float(cdc_emb),
                            "partos_previos": float(cdc_par),
                            "hijos_vivos_previos": float(cdc_viv),
                            "perdidas_previas": float(cdc_perd),
                            "rf_cesarn": float(cdc_cesarn),
                            "bmi": float(cdc_bmi),
                            "cig0_r": float(cdc_cig0) if cdc_cig0 is not None else float("nan"),
                            "ilp_r11": float(cdc_ilp) if cdc_ilp is not None else float("nan"),
                            "estado_civil": int(cdc_est),
                            "nivel_educacion": int(cdc_niv),
                            "pluralidad": int(cdc_plu),
                            "rf_ppterm": int(cdc_ppterm),
                            "rf_pdiab": int(cdc_pdiab),
                            "rf_phype": int(cdc_phype),
                            "rf_inftr": int(cdc_inftr),
                        }
                    ]
                )
                out_cdc, probs_cdc = predict_cdc_batch(row_cdc, cdc_bundle)
                p_val = float(probs_cdc[0])
                pred_val = int(out_cdc["prediccion_binaria"].iloc[0])
                with st.container(border=True):
                    r1, r2 = st.columns(2)
                    r1.metric("Puntuación experimental del modelo (CDC-B)", f"{p_val:.2%}")
                    r2.metric("Umbral aplicado", f"{cdc_bundle['threshold']:.2f}")
                    if pred_val == 1:
                        st.warning("Por encima del umbral de clasificación. Ejemplo sintético ilustrativo (modelo entrenado con datos de EE. UU.), no es diagnóstico ni validación en Ecuador.")
                    else:
                        st.success("Por debajo del umbral de clasificación. Ejemplo sintético ilustrativo (modelo entrenado con datos de EE. UU.), no es diagnóstico ni validación en Ecuador.")

            st.divider()
            st.markdown("#### Evaluación por lote con plantilla sintética (CDC-B)")
            st.caption("Procesamiento estrictamente en memoria (máximo 10 MB y 50,000 filas). Use solo datos sintéticos o autorizados.")
            tpl_cdc = build_cdc_synthetic_template()
            st.download_button(
                "Descargar plantilla CSV sintética (16 variables CDC-B)",
                data=tpl_cdc.to_csv(index=False).encode("utf-8"),
                file_name="plantilla_sintetica_cdc_16cols.csv",
                mime="text/csv",
            )
            up_cdc = st.file_uploader("Subir CSV sintético para demostración CDC-B", type=["csv"], key="up_cdc_csv")
            if up_cdc is not None:
                if up_cdc.size > MAX_CSV_BYTES:
                    st.error(f"El archivo supera el límite de {MAX_CSV_BYTES // (1024 * 1024)} MB.")
                else:
                    try:
                        raw_cdc = pd.read_csv(io.BytesIO(up_cdc.getvalue()), dtype=str, keep_default_na=False)
                        df_cdc_val, errs_cdc = validate_cdc_df(raw_cdc)
                        if errs_cdc:
                            st.error("Se encontraron errores de validación en el CSV:")
                            for e in errs_cdc:
                                st.write(f"- {e}")
                        else:
                            res_cdc_df, _ = predict_cdc_batch(df_cdc_val, cdc_bundle)
                            st.success(f"Procesadas {len(res_cdc_df):,} filas en memoria.")
                            st.dataframe(res_cdc_df, use_container_width=True)
                            st.download_button(
                                "Descargar resultados CDC-B (CSV)",
                                data=res_cdc_df.to_csv(index=False).encode("utf-8"),
                                file_name="resultados_demostracion_cdc_b.csv",
                                mime="text/csv",
                            )
                    except Exception as exc:
                        st.error(f"No se pudo leer el archivo CSV: {exc}")

        if cdc_contract is not None:
            st.divider()
            st.markdown("#### Resultados del modelo con datos de Estados Unidos")
            st.caption(
                f"El entrenamiento se realizó con registros CDC de 2022 (n={cdc_contract['conteos']['cdc_2022_train']:,}), "
                f"los registros de enero a agosto de 2023 se usaron para validación durante el entrenamiento y selección de umbral "
                f"(n={cdc_contract['conteos']['cdc_2023_es_m1_4']:,} y n={cdc_contract['conteos']['cdc_2023_val_m5_8']:,}), "
                f"y los registros de septiembre a diciembre de 2023 (n={cdc_contract['conteos']['cdc_2023_test_intacto_m9_12']:,}) se reservaron para la evaluación final. "
                "La sensibilidad (recall) indica qué proporción de los partos prematuros reales detectó el modelo. "
                "Los modelos CDC-A (8 variables, umbral 0.14) y CDC-B (16 variables, umbral 0.16) utilizaron umbrales distintos, por lo que sus diferencias no deben atribuirse únicamente al número de variables. "
                "Estas cifras corresponden exclusivamente a EE. UU. y no representan validación en Ecuador."
            )
            m_cdcb_test = cdc_contract["CDC_B_16cols"]["mlp_test_2023_m9_12"]
            ck1, ck2, ck3, ck4 = st.columns(4)
            ck1.metric("Accuracy (CDC-B prueba)", f"{m_cdcb_test['accuracy']:.4f}")
            ck2.metric("Sensibilidad (CDC-B)", f"{m_cdcb_test['recall']:.4f}")
            ck3.metric("Precisión (CDC-B)", f"{m_cdcb_test['precision']:.4f}")
            ck4.metric("ROC-AUC (CDC-B)", f"{m_cdcb_test['roc_auc']:.4f}")
            cdc_rows = []
            for sch_key, sch_label in [("CDC_A_8cols", "CDC-A (8 comunes)"), ("CDC_B_16cols", "CDC-B (16 clínicas)")]:
                for split_key, split_label in [
                    ("mlp_train_2022", "Entrenamiento (CDC 2022)"),
                    ("mlp_val_2023_m5_8", "Validación (CDC 2023, mayo–agosto)"),
                    ("mlp_test_2023_m9_12", "Prueba, septiembre a diciembre de 2023"),
                    ("mlp_exploratoria_2024", "Evaluación exploratoria de 2024"),
                ]:
                    m = cdc_contract[sch_key][split_key]
                    cdc_rows.append(
                        {
                            "Esquema": sch_label,
                            "Conjunto (EE. UU.)": split_label,
                            "N": m["n"],
                            "Prevalencia": round(m["prevalencia"], 4),
                            "Acc. trivial": round(m["accuracy_trivial_mayoritaria"], 4),
                            "Umbral": m["umbral"],
                            "Accuracy": round(m["accuracy"], 4),
                            "Recall": round(m["recall"], 4),
                            "Precisión": round(m["precision"], 4),
                            "F1": round(m["f1"], 4),
                            "ROC-AUC": round(m["roc_auc"], 4),
                            "PR-AUC": round(m["pr_auc"], 4),
                            "Brier": round(m["brier_score"], 4),
                            "ECE": round(m["ece_10_bins"], 4),
                        }
                    )
            st.dataframe(pd.DataFrame(cdc_rows), use_container_width=True)

            mc1, mc2 = st.columns(2)
            with mc1:
                render_confusion_matrix(
                    cdc_contract["CDC_A_8cols"]["mlp_test_2023_m9_12"]["matriz_confusion"],
                    title="CDC-A (8 cols, umbral 0.14) — Prueba, septiembre a diciembre de 2023 (EE. UU.)",
                )
            with mc2:
                render_confusion_matrix(
                    cdc_contract["CDC_B_16cols"]["mlp_test_2023_m9_12"]["matriz_confusion"],
                    title="CDC-B (16 cols, umbral 0.16) — Prueba, septiembre a diciembre de 2023 (EE. UU.)",
                )

            with st.container(border=True):
                render_png_inline(CDC_CURVES_PATH, "Curvas de pérdida y PR-AUC en validación durante el entrenamiento (CDC-A vs CDC-B)")


if __name__ == "__main__":
    main()
