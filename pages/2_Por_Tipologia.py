"""
Página: Por Tipología · Clustering
Exploración por tipología de territorio + análisis de clustering.
Configuración persistente (k y nombres) en outputs/cluster_config.json.
"""
import sys
import json
import io
import requests
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

from src.data_loader import get_panel, get_panel_clusters
from src.config import COVID_YEARS
from src.analysis.clustering import (
    FEATURE_COLS, prepare_features,
    silhouette_analysis, elbow_inertia,
    fit_kmeans, pca_2d,
)

# ── Constants ─────────────────────────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent.parent / "outputs" / "cluster_config.json"
SUGGESTIONS = [
    "Costa turística", "Gran ciudad", "Interior bajo", "Mixto / Atípico",
    "Litoral medio", "Archipiélago", "Metropolitano", "Rural/Periférico",
]
CCAA_TO_NUTS2 = {
    "Galicia":                       "ES11",
    "Asturias, Principado de":       "ES12",
    "Cantabria":                     "ES13",
    "País Vasco":                    "ES21",
    "Navarra, Comunidad Foral de":   "ES22",
    "Rioja, La":                     "ES23",
    "Aragón":                        "ES24",
    "Madrid, Comunidad de":          "ES30",
    "Castilla y León":               "ES41",
    "Castilla - La Mancha":          "ES42",
    "Extremadura":                   "ES43",
    "Cataluña":                      "ES51",
    "Comunitat Valenciana":          "ES52",
    "Balears, Illes":                "ES53",
    "Andalucía":                     "ES61",
    "Murcia, Región de":             "ES62",
    "Ceuta":                         "ES63",
    "Melilla":                       "ES64",
    "Canarias":                      "ES70",
}
_GEOJSON_CACHE = Path(__file__).parent.parent / "data" / "ccaa_nuts2.geojson"
_NUTS2_URL = (
    "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/"
    "NUTS_RG_20M_2021_4326_LEVL_2.geojson"
)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _default_name(i: int) -> str:
    return SUGGESTIONS[i] if i < len(SUGGESTIONS) else f"Tipo {i + 1}"


def _load_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"k": 4, "names": {}}


def _save_config(k: int, names: dict):
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"k": k, "names": {str(i): n for i, n in names.items()}},
            f, ensure_ascii=False, indent=2,
        )


@st.cache_data(show_spinner="Descargando mapa de CCAA… (solo la primera vez)")
def _get_nuts2_spain():
    if _GEOJSON_CACHE.exists():
        with open(_GEOJSON_CACHE, encoding="utf-8") as f:
            return json.load(f)
    try:
        r = requests.get(_NUTS2_URL, timeout=30)
        r.raise_for_status()
        geojson = r.json()
        geojson["features"] = [
            feat for feat in geojson["features"]
            if feat["properties"].get("CNTR_CODE") == "ES"
        ]
        _GEOJSON_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(_GEOJSON_CACHE, "w", encoding="utf-8") as f:
            json.dump(geojson, f)
        return geojson
    except Exception as e:
        st.error(f"No se pudo descargar el mapa: {e}")
        return None


@st.cache_data(show_spinner=False)
def _prepare_features_cached(_panel):
    """Wrapper cacheado para evitar recomputar features en cada interacción."""
    return prepare_features(_panel, year=None)


# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Por Tipología", page_icon="🏷️", layout="wide")
st.title("🏷️ Tipologías de Territorio")
st.markdown(
    "Compara la evolución de turismo, migración y vivienda según el **tipo de territorio** "
    "identificado por el análisis de clustering. Configura los grupos en la barra lateral."
)

# ── Load persistent config ────────────────────────────────────────────────────
cfg = _load_config()
saved_k = cfg.get("k", 4)
saved_names = cfg.get("names", {})

# ── Sidebar: persistent cluster config ───────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuración del clustering")
    k_sel = st.slider("Número de clusters (k)", 2, 8, saved_k,
                      help="Ajusta k y el clustering se recalcula automáticamente.")
    st.divider()

    # Initialize or reset names in session state when k changes
    if "clu_k" not in st.session_state or st.session_state["clu_k"] != k_sel:
        st.session_state["clu_k"] = k_sel
        for i in range(k_sel):
            if k_sel == saved_k:
                st.session_state[f"cname_{i}"] = saved_names.get(str(i), _default_name(i))
            else:
                st.session_state[f"cname_{i}"] = _default_name(i)

    st.markdown("**Nombres de cada grupo:**")
    for i in range(k_sel):
        st.text_input(f"Cluster {i}", key=f"cname_{i}")

    st.divider()
    if st.button("💾 Guardar configuración", type="primary", use_container_width=True):
        names_to_save = {i: st.session_state[f"cname_{i}"] for i in range(k_sel)}
        _save_config(k_sel, names_to_save)
        st.success("✅ Configuración guardada.")
        st.rerun()

    if k_sel != saved_k:
        st.info(
            f"⚠️ k={k_sel} aún no guardado (guardado: k={saved_k}). "
            "Pulsa **Guardar** para aplicar."
        )

# ── Load data ─────────────────────────────────────────────────────────────────
panel = get_panel()
panel_c, km, coords, ccaa_names_list = get_panel_clusters(k=k_sel)

# Active cluster labels (always from session state so live edits are reflected)
cluster_labels = {
    i: st.session_state.get(f"cname_{i}", _default_name(i))
    for i in range(k_sel)
}
panel_c["tipo"] = panel_c["cluster"].map(cluster_labels)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_tip, tab_clu = st.tabs(["🏷️ Explorador por Tipología", "🔬 Análisis de Clustering"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB TIPOLOGÍAS
# ══════════════════════════════════════════════════════════════════════════════
with tab_tip:
    cluster_ids = sorted(panel_c["cluster"].dropna().unique().astype(int))
    tipos = [cluster_labels[c] for c in cluster_ids if c in cluster_labels]
    tipo_sel = st.selectbox("Selecciona tipología de territorio", tipos)
    cluster_num = next((c for c, v in cluster_labels.items() if v == tipo_sel), cluster_ids[0])

    df_tipo = panel_c[panel_c["cluster"] == cluster_num].copy()
    ccaas_tipo = sorted(panel_c[panel_c["cluster"] == cluster_num]["ccaa"].dropna().unique())

    col_info, col_ccaas = st.columns([2, 1])
    with col_info:
        st.subheader(f"Perfil – {tipo_sel}")
        df_media = df_tipo[
            ["viajeros_total", "flujo_inmigracion_ext", "ipv", "viviendas_turisticas"]
        ].mean()
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric(
            "🛎️ Viajeros totales (media)",
            f"{df_media['viajeros_total']/1e6:.1f} M" if not pd.isna(df_media["viajeros_total"]) else "—",
        )
        mc2.metric(
            "✈️ Flujo inm. ext. (media)",
            f"{df_media['flujo_inmigracion_ext']:,.0f}" if not pd.isna(df_media["flujo_inmigracion_ext"]) else "—",
        )
        mc3.metric(
            "🏷️ IPV medio",
            f"{df_media['ipv']:.1f}" if not pd.isna(df_media["ipv"]) else "—",
        )
        mc4.metric(
            "🏖️ Viv. turísticas (media)",
            f"{int(df_media['viviendas_turisticas']):,}".replace(",", ".")
            if not pd.isna(df_media["viviendas_turisticas"]) else "—",
        )

    with col_ccaas:
        st.subheader("CCAA en este grupo")
        for ccaa in ccaas_tipo:
            st.markdown(f"• {ccaa}")

    st.divider()

    # Comparativa de tipologías
    st.subheader("Comparativa de tipologías por variable")
    ctab1, ctab2, ctab3 = st.tabs(["🛎️ Turismo", "✈️ Migración", "🏷️ Vivienda"])

    def _fig_por_tipo(col, ylabel, scale=1):
        df_agg = panel_c.groupby(["tipo", "año"])[col].mean().reset_index()
        df_agg["valor"] = df_agg[col] / scale
        fig = px.line(
            df_agg, x="año", y="valor", color="tipo", markers=True,
            labels={"valor": ylabel, "año": "", "tipo": "Tipología"},
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        for yr in COVID_YEARS:
            fig.add_vline(x=yr, line_dash="dash", line_color="red", opacity=0.4)
        fig.update_layout(height=380, legend=dict(orientation="h", y=-0.2))
        return fig

    with ctab1:
        st.plotly_chart(
            _fig_por_tipo("viajeros_total", "Viajeros totales (millones)", 1e6),
            use_container_width=True,
        )
    with ctab2:
        st.plotly_chart(
            _fig_por_tipo("flujo_inmigracion_ext", "Flujo inm. exterior (miles)", 1e3),
            use_container_width=True,
        )
    with ctab3:
        st.plotly_chart(
            _fig_por_tipo("ipv", "IPV (base 2015=100)"),
            use_container_width=True,
        )

    st.divider()

    # Patrón canónico
    st.subheader(f"Patrón canónico – {tipo_sel}")
    df_tipo_agg = df_tipo.groupby("año")[
        ["viajeros_total", "flujo_inmigracion_ext", "ipv"]
    ].mean().reset_index()

    fig_can = go.Figure()
    fig_can.add_trace(go.Scatter(
        x=df_tipo_agg["año"], y=df_tipo_agg["ipv"],
        name="IPV", yaxis="y1", mode="lines+markers",
        line=dict(color="#2CA02C", width=2),
    ))
    fig_can.add_trace(go.Scatter(
        x=df_tipo_agg["año"], y=df_tipo_agg["viajeros_total"] / 1e6,
        name="Viajeros totales (M)", yaxis="y2", mode="lines+markers",
        line=dict(color="#1F77B4", width=2, dash="dash"),
    ))
    fig_can.add_trace(go.Scatter(
        x=df_tipo_agg["año"], y=df_tipo_agg["flujo_inmigracion_ext"] / 1e3,
        name="Inm. exterior (miles)", yaxis="y3", mode="lines+markers",
        line=dict(color="#FF7F0E", width=2, dash="dot"),
    ))
    for yr in COVID_YEARS:
        fig_can.add_vrect(x0=yr - 0.4, x1=yr + 0.4, fillcolor="red", opacity=0.07, line_width=0)
    fig_can.update_layout(
        xaxis=dict(title="Año", dtick=1, domain=[0, 0.82]),
        yaxis=dict(
            title=dict(text="IPV", font=dict(color="#2CA02C")),
            tickfont=dict(color="#2CA02C"),
        ),
        yaxis2=dict(
            title=dict(text="Viajeros (M)", font=dict(color="#1F77B4")),
            tickfont=dict(color="#1F77B4"),
            overlaying="y", side="right", anchor="free", position=0.86,
        ),
        yaxis3=dict(
            title=dict(text="Inm. exterior (miles)", font=dict(color="#FF7F0E")),
            tickfont=dict(color="#FF7F0E"),
            overlaying="y", side="right", anchor="free", position=0.94,
        ),
        height=430, hovermode="x unified",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(r=60),
    )
    st.plotly_chart(fig_can, use_container_width=True)

    # Mapa de tipologías
    st.divider()
    st.subheader("Mapa de tipologías")
    geojson_spain = _get_nuts2_spain()

    df_mapa = (
        panel_c.sort_values("año").groupby("ccaa").last()
        .reset_index()[["ccaa", "cluster", "tipo", "ipv", "viajeros_total", "flujo_inmigracion_ext"]]
        .dropna(subset=["ccaa", "cluster"])
    )
    df_mapa["nuts2"] = df_mapa["ccaa"].map(CCAA_TO_NUTS2)
    df_mapa["ipv_fmt"] = df_mapa["ipv"].apply(lambda v: f"{v:.1f}" if pd.notna(v) else "—")
    df_mapa["viajeros_fmt"] = df_mapa["viajeros_total"].apply(
        lambda v: f"{v/1e6:.1f} M" if pd.notna(v) else "—"
    )
    df_mapa["saldo_fmt"] = df_mapa["flujo_inmigracion_ext"].apply(
        lambda v: f"{v/1e3:.0f} k" if pd.notna(v) else "—"
    )

    if geojson_spain:
        fig_map = px.choropleth(
            df_mapa.dropna(subset=["nuts2"]),
            geojson=geojson_spain,
            locations="nuts2",
            featureidkey="properties.NUTS_ID",
            color="tipo",
            hover_name="ccaa",
            hover_data={
                "nuts2": False, "tipo": True,
                "ipv_fmt": True, "viajeros_fmt": True, "saldo_fmt": True,
            },
            labels={
                "tipo": "Tipología", "ipv_fmt": "IPV",
                "viajeros_fmt": "Viajeros", "saldo_fmt": "Saldo migr.",
            },
            color_discrete_sequence=px.colors.qualitative.Set2,
            height=540,
            title="Distribución de tipologías en España",
        )
        fig_map.update_geos(fitbounds="locations", visible=False)
        fig_map.update_layout(
            legend=dict(orientation="h", y=-0.05),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.warning("No se pudo cargar el mapa. Comprueba la conexión a internet.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
with tab_clu:
    st.markdown(
        "Identifica **tipologías de territorio** según su comportamiento conjunto "
        "en turismo, migración y vivienda. Ajusta el número de grupos en la barra lateral."
    )

    metodo = st.radio(
        "Método de clustering (para este análisis)",
        ["K-Means", "Jerárquico (Ward)"],
        index=0, horizontal=True,
    )

    df_scaled, scaler, df_orig = _prepare_features_cached(panel)
    X = df_scaled[FEATURE_COLS].values
    ccaa_names_clu = df_scaled["ccaa"].tolist()

    if len(X) < k_sel:
        st.error(f"Solo hay {len(X)} CCAA con datos completos; elige k ≤ {len(X) - 1}.")
        st.stop()

    if metodo == "K-Means":
        labels = km.labels_
    else:
        from src.analysis.clustering import fit_hierarchical
        hc = fit_hierarchical(X, n_clusters=k_sel, linkage="ward")
        labels = hc.labels_

    df_orig_clu = df_orig.copy()
    df_orig_clu["cluster"] = labels

    # 1. Selección del k óptimo
    st.subheader("1. Selección del número óptimo de clusters")
    col_elbow, col_sil = st.columns(2)

    with col_elbow:
        inertias = elbow_inertia(X)
        fig_elb = px.line(
            x=list(inertias.keys()), y=list(inertias.values()),
            markers=True,
            labels={"x": "k", "y": "Inercia (WCSS)"},
            title="Método del codo",
            color_discrete_sequence=["#1F77B4"],
        )
        fig_elb.add_vline(
            x=k_sel, line_dash="dash", line_color="red",
            annotation_text=f"k={k_sel} seleccionado",
        )
        st.plotly_chart(fig_elb, use_container_width=True)

    with col_sil:
        scores = silhouette_analysis(X)
        fig_sil = px.line(
            x=list(scores.keys()), y=list(scores.values()),
            markers=True,
            labels={"x": "k", "y": "Silhouette score"},
            title="Análisis de Silhouette",
            color_discrete_sequence=["#FF7F0E"],
        )
        fig_sil.add_vline(x=k_sel, line_dash="dash", line_color="red")
        best_k = max(scores, key=scores.get)
        fig_sil.add_annotation(
            x=best_k, y=scores[best_k],
            text=f"Mejor k={best_k} ({scores[best_k]:.3f})",
            showarrow=True, arrowhead=2,
        )
        st.plotly_chart(fig_sil, use_container_width=True)

    st.caption(
        f"Silhouette actual (k={k_sel}): **{scores.get(k_sel, 'N/A'):.3f}** · "
        f"Mejor opción según silhouette: k={best_k} ({scores[best_k]:.3f})"
    )

    st.divider()

    # 2. Dendrograma
    st.subheader("2. Dendrograma (clustering jerárquico Ward)")
    Z = linkage(X, method="ward")
    fig_dend, ax = plt.subplots(figsize=(14, 4))
    dendrogram(
        Z, labels=ccaa_names_clu, leaf_rotation=40, leaf_font_size=9,
        color_threshold=0, above_threshold_color="gray", ax=ax,
    )
    ax.set_ylabel("Distancia")
    ax.set_title(f"Dendrograma – CCAA · k={k_sel} seleccionado", fontsize=11)
    plt.tight_layout()
    buf = io.BytesIO()
    fig_dend.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0)
    st.image(buf, use_container_width=True)
    plt.close(fig_dend)

    st.divider()

    # 3. PCA 2D
    st.subheader("3. Visualización PCA 2D")
    _, pca_obj = pca_2d(X)
    var_exp = pca_obj.explained_variance_ratio_
    st.caption(
        f"Varianza explicada: PC1 {var_exp[0]:.1%} · PC2 {var_exp[1]:.1%} · "
        f"Total {sum(var_exp):.1%}"
    )
    df_pca = pd.DataFrame({
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
        "Cluster": labels.astype(str),
        "CCAA": ccaa_names_clu,
    })
    fig_pca = px.scatter(
        df_pca, x="PC1", y="PC2", color="Cluster", text="CCAA",
        labels={"PC1": f"PC1 ({var_exp[0]:.1%})", "PC2": f"PC2 ({var_exp[1]:.1%})"},
        title="Proyección PCA 2D de las CCAA",
        color_discrete_sequence=px.colors.qualitative.Set2,
        height=450,
    )
    fig_pca.update_traces(textposition="top center", textfont_size=9)
    fig_pca.update_layout(legend_title="Cluster")
    st.plotly_chart(fig_pca, use_container_width=True)

    st.divider()

    # 4. Perfil de clusters
    st.subheader("4. Perfil de cada cluster")
    perfil_raw = df_orig_clu.groupby("cluster")[FEATURE_COLS].mean().round(1)
    perfil_norm = pd.DataFrame(
        (perfil_raw.values - perfil_raw.values.mean(axis=0))
        / (perfil_raw.values.std(axis=0) + 1e-9),
        index=perfil_raw.index,
        columns=FEATURE_COLS,
    )
    col_raw, col_norm = st.columns(2)
    with col_raw:
        st.markdown("**Medias originales**")
        st.dataframe(
            perfil_raw.style.background_gradient(axis=0, cmap="YlOrRd"),
            use_container_width=True,
        )
    with col_norm:
        st.markdown("**Medias estandarizadas (z-score)**")
        fig_perf = px.bar(
            perfil_norm.reset_index().melt(id_vars="cluster"),
            x="variable", y="value", color="cluster",
            barmode="group",
            labels={"variable": "", "value": "z-score", "cluster": "Cluster"},
            color_discrete_sequence=px.colors.qualitative.Set2,
            height=320,
        )
        fig_perf.add_hline(y=0, line_dash="dot", line_color="gray")
        st.plotly_chart(fig_perf, use_container_width=True)

    st.divider()

    # 5. Asignación de CCAA
    st.subheader("5. Asignación de CCAA a clusters")
    df_asig = (
        df_orig_clu[["ccaa", "cluster"]]
        .sort_values(["cluster", "ccaa"])
        .reset_index(drop=True)
    )
    df_asig["etiqueta"] = df_asig["cluster"].map(cluster_labels)
    st.dataframe(df_asig, use_container_width=True, height=380)

    st.divider()

    # 6. Exportar
    st.subheader("6. Exportar resultados")
    csv_out = df_asig.to_csv(index=False, sep=";", encoding="utf-8-sig")
    st.download_button(
        label="⬇️ Descargar asignación de clusters (CSV)",
        data=csv_out.encode("utf-8-sig"),
        file_name=f"clusters_k{k_sel}.csv",
        mime="text/csv",
    )
