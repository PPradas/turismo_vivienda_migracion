"""
Página principal (Overview) – Resumen nacional
Ejecutar con: streamlit run app.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import math as _math
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from src.data_loader import get_panel, kpis_nacionales
from src.config import COVID_YEARS, YEAR_START, YEAR_END

st.set_page_config(
    page_title="Turismo · Inmigración · Vivienda – España",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏠 TFM – Patricia Pradas")
    st.markdown(
        "Análisis de la relación entre flujos turísticos, "
        "migratorios y el mercado de la vivienda en España."
    )
    st.divider()
    st.markdown("**Navega por las secciones:**")
    st.markdown("- 🏠 Overview *(esta página)*")
    st.markdown("- 📍 Por CCAA")
    st.markdown("- 🏷️ Por Tipología · Clustering")
    st.markdown("- 🔬 Hipótesis")

# ── Datos ─────────────────────────────────────────────────────────────────────
panel    = get_panel()
año_max  = int(panel["año"].max())
kpis     = kpis_nacionales(panel, año_max)
kpis_ant = kpis_nacionales(panel, año_max - 1)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _fmt(val, fmt, suffix="", fallback="—"):
    if val is None or (isinstance(val, float) and (_math.isnan(val) or val == 0)):
        return fallback
    return f"{val:{fmt}}{suffix}"


def _delta(a, b, fmt, suffix=""):
    if any(v is None or (isinstance(v, float) and (_math.isnan(v) or v == 0))
           for v in [a, b]):
        return None
    pct = (a - b) / abs(b) * 100
    return f"{a - b:+{fmt}}{suffix} ({pct:+.1f}%)"


def _covid(fig):
    for yr in COVID_YEARS:
        fig.add_vline(
            x=yr, line_dash="dash", line_color="red", opacity=0.45,
            annotation_text="COVID" if yr == COVID_YEARS[0] else "",
            annotation_position="top right",
        )
    return fig


def _mejor_año_col(col, scale=1):
    for y in sorted(panel["año"].dropna().unique().astype(int), reverse=True):
        v = panel[panel["año"] == y][col].sum(min_count=1)
        if v and not _math.isnan(float(v)) and v > 0:
            vp = panel[panel["año"] == y - 1][col].sum(min_count=1)
            return y, float(v) / scale, (float(vp) / scale if not _math.isnan(float(vp)) else None)
    return año_max, None, None


# ── Título ────────────────────────────────────────────────────────────────────
st.title("🏠 Turismo, Inmigración y Vivienda en España")
st.markdown(
    f"Análisis de la relación entre flujos turísticos, migratorios y el mercado de la vivienda en España · "
    f"**Datos INE {YEAR_START}–{YEAR_END}**"
)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_res, tab_tur, tab_mig, tab_viv = st.tabs(
    ["📋 Resumen", "🛎️ Turismo", "✈️ Inmigración", "🏠 Vivienda"]
)

# ══════════════════════════════════════════════════════════════════════════════
# TAB RESUMEN
# ══════════════════════════════════════════════════════════════════════════════
with tab_res:
    st.markdown(
        "España registra un crecimiento simultáneo de turismo, inmigración y precio de la vivienda en la última década.  \n"
        "Este TFM analiza si esos tres fenómenos están estadísticamente asociados y cómo se estructuran territorialmente esas relaciones."
    )
    st.divider()

    # ── Tres tarjetas con el dato más llamativo de cada dimensión ─────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("### 🛎️ Turismo")
            ya, va, vap = _mejor_año_col("viajeros_total", 1e6)
            st.metric(f"Viajeros totales ({ya})",
                      _fmt(va, ".1f", " M"),
                      _delta(va, vap, ".1f", f" M vs {ya-1}"),
                      help="Suma de viajeros en hoteles y apartamentos turísticos")
            st.caption("Hoteles + apartamentos turísticos · Encuesta de Ocupación INE")

    with c2:
        with st.container(border=True):
            st.markdown("### ✈️ Inmigración")
            yi, vi, vip = _mejor_año_col("flujo_inmigracion_ext", 1e3)
            st.metric(f"Saldo migratorio exterior ({yi})",
                      _fmt(vi, ".0f", " k personas"),
                      _delta(vi, vip, ".0f", f" k vs {yi-1}"),
                      help="Inmigraciones del extranjero menos emigraciones al extranjero")
            st.caption("Saldo neto exterior · EMCR + serie semestral INE")

    with c3:
        with st.container(border=True):
            st.markdown("### 🏠 Vivienda")
            st.metric(f"IPV medio nacional ({año_max})",
                      _fmt(kpis["ipv_medio"], ".1f", " pts"),
                      _delta(kpis["ipv_medio"], kpis_ant["ipv_medio"],
                             ".1f", f" pts vs {año_max-1}"),
                      help="Índice de Precios de Vivienda. Base 2015=100.")
            st.caption("Índice de Precios de Vivienda (IPV) · INE · Base 2015=100")

    st.divider()

    # ── Patrón nacional conjunto: variación % respecto a 2016 ────────────────
    st.subheader(f"Evolución conjunta nacional — variación respecto a {YEAR_START}")
    st.caption(
        "Variación porcentual de cada dimensión respecto a su valor en 2016. "
        "0% = igual que en 2016. Se aprecia el impacto del COVID-19 en turismo e inmigración "
        "y la resistencia del precio de la vivienda."
    )

    nac_tur = panel.groupby("año")["viajeros_total"].sum()
    nac_mig = panel.groupby("año")["flujo_inmigracion_ext"].sum()
    nac_ipv = panel.groupby("año")["ipv"].mean()

    años_comunes = sorted(set(nac_tur.index) & set(nac_mig.index) & set(nac_ipv.index))

    def _pct_change(serie):
        base = serie.loc[YEAR_START] if YEAR_START in serie.index else serie.iloc[0]
        if not base or _math.isnan(float(base)) or base == 0:
            return serie * 0
        return (serie - base) / abs(base) * 100

    df_pct = pd.DataFrame({
        "año": años_comunes,
        "Viajeros totales":       _pct_change(nac_tur).reindex(años_comunes).values,
        "Saldo migratorio ext.":  _pct_change(nac_mig).reindex(años_comunes).values,
        "IPV (precio vivienda)":  _pct_change(nac_ipv).reindex(años_comunes).values,
    })
    df_pct = df_pct.melt(id_vars="año", var_name="serie", value_name="variación (%)")

    fig_pct = px.line(
        df_pct, x="año", y="variación (%)", color="serie", markers=True,
        labels={"variación (%)": f"Variación vs {YEAR_START} (%)", "año": "", "serie": ""},
        color_discrete_map={
            "Viajeros totales":       "#1F77B4",
            "Saldo migratorio ext.":  "#FF7F0E",
            "IPV (precio vivienda)":  "#2CA02C",
        },
    )
    for yr in COVID_YEARS:
        fig_pct.add_vrect(x0=yr - 0.4, x1=yr + 0.4,
                          fillcolor="red", opacity=0.07, line_width=0,
                          annotation_text="COVID" if yr == COVID_YEARS[0] else "",
                          annotation_position="top left")
    fig_pct.add_hline(y=0, line_dash="dot", line_color="gray", opacity=0.5)
    fig_pct.update_layout(
        legend=dict(orientation="h", y=-0.15),
        height=420,
        hovermode="x unified",
        xaxis=dict(dtick=1),
    )
    st.plotly_chart(fig_pct, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB TURISMO
# ══════════════════════════════════════════════════════════════════════════════
with tab_tur:
    st.markdown(
        "Evolución del número de turistas alojados en establecimientos reglados "
        "(hoteles y apartamentos turísticos) según la Encuesta de Ocupación Hotelera "
        "y la Encuesta de Ocupación en Apartamentos Turísticos del INE."
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        ya, va, vap = _mejor_año_col("viajeros_total", 1e6)
        st.metric(f"Total viajeros ({ya})", _fmt(va, ".1f", " M"),
                  _delta(va, vap, ".1f", f" M vs {ya-1}"),
                  help="Suma de viajeros en hoteles y apartamentos turísticos")
    with k2:
        yh, vh, vhp = _mejor_año_col("viajeros_hotel", 1e6)
        st.metric(f"En hoteles ({yh})", _fmt(vh, ".1f", " M"),
                  _delta(vh, vhp, ".1f", f" M vs {yh-1}"))
    with k3:
        yap, vap2, vap2p = _mejor_año_col("viajeros_apart", 1e6)
        st.metric(f"En apartamentos ({yap})", _fmt(vap2, ".1f", " M"),
                  _delta(vap2, vap2p, ".1f", f" M vs {yap-1}"))

    c1, c2 = st.columns(2)
    with c1:
        nac_tot = panel.groupby("año")["viajeros_total"].sum().reset_index()
        nac_tot["M"] = nac_tot["viajeros_total"] / 1e6
        fig = px.bar(nac_tot, x="año", y="M",
                     labels={"M": "Millones de viajeros", "año": ""},
                     title=f"Total viajeros en alojamientos turísticos reglados ({YEAR_START}–{año_max})",
                     color_discrete_sequence=["#1F77B4"])
        _covid(fig)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        nac_h = panel.groupby("año")["viajeros_hotel"].sum().reset_index()
        nac_h["M"] = nac_h["viajeros_hotel"] / 1e6
        nac_h["tipo"] = "Hotel"
        nac_a = panel.groupby("año")["viajeros_apart"].sum().reset_index()
        nac_a["M"] = nac_a["viajeros_apart"] / 1e6
        nac_a = nac_a.rename(columns={"viajeros_apart": "viajeros_hotel"})
        nac_a["tipo"] = "Apartamento turístico"
        comp = pd.concat([nac_h[["año", "M", "tipo"]], nac_a[["año", "M", "tipo"]]])
        fig2 = px.line(comp, x="año", y="M", color="tipo", markers=True,
                       labels={"M": "Millones de viajeros", "año": "", "tipo": ""},
                       title="Comparativa hotel vs apartamento turístico",
                       color_discrete_map={"Hotel": "#1F77B4",
                                           "Apartamento turístico": "#AEC7E8"})
        _covid(fig2)
        fig2.update_layout(legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB INMIGRACIÓN
# ══════════════════════════════════════════════════════════════════════════════
with tab_mig:
    st.markdown(
        "Evolución de los flujos migratorios con el extranjero por CCAA. "
        "El **saldo migratorio exterior** es la diferencia entre inmigraciones y "
        "emigraciones con el extranjero. Fuentes: serie EMCR del INE (2021–2024) "
        "y serie semestral provincial (2016–2020)."
    )

    km1, km2 = st.columns(2)
    with km1:
        yi, vi, vip = _mejor_año_col("flujo_inmigracion_ext", 1e3)
        st.metric(f"Saldo migratorio exterior ({yi})",
                  _fmt(vi, ".0f", " k personas"),
                  _delta(vi, vip, ".0f", f" k vs {yi-1}"),
                  help="Saldo neto: inmigraciones del extranjero menos emigraciones al extranjero")
    with km2:
        saldo_max = panel.groupby("año")["saldo_migratorio_ext"].sum()
        año_pico  = int(saldo_max.idxmax())
        val_pico  = saldo_max.max() / 1e3
        st.metric("Año de mayor saldo registrado", f"{año_pico}",
                  f"{val_pico:.0f} k personas",
                  help="Año con mayor saldo migratorio exterior neto acumulado nacional")

    c1, c2 = st.columns(2)
    with c1:
        nac_fl = panel.groupby("año")["flujo_inmigracion_ext"].sum().reset_index()
        nac_fl["k"] = nac_fl["flujo_inmigracion_ext"] / 1e3
        fig3 = px.line(nac_fl, x="año", y="k", markers=True,
                       labels={"k": "Miles de personas", "año": ""},
                       title="Saldo migratorio exterior neto — evolución nacional",
                       color_discrete_sequence=["#FF7F0E"])
        _covid(fig3)
        st.plotly_chart(fig3, use_container_width=True)

    with c2:
        fig4 = px.bar(nac_fl, x="año", y="k",
                      labels={"k": "Miles de personas", "año": ""},
                      title="Saldo migratorio exterior neto — barras",
                      color_discrete_sequence=["#FFBB78"])
        fig4.add_hline(y=0, line_color="gray", line_dash="dot")
        _covid(fig4)
        st.plotly_chart(fig4, use_container_width=True)

    st.caption(
        "ℹ️ **Nota sobre la fuente**: 2016–2020 procede de la serie semestral provincial del INE "
        "(saldo con el extranjero, agregada a CCAA). 2021–2024 procede de la EMCR anual por CCAA. "
        "Ambas series miden el mismo concepto y son metodológicamente compatibles."
    )

# ══════════════════════════════════════════════════════════════════════════════
# TAB VIVIENDA
# ══════════════════════════════════════════════════════════════════════════════
with tab_viv:
    st.markdown(
        "Evolución del precio de la vivienda (IPV) y del stock de viviendas turísticas "
        "anunciadas en plataformas (estadística experimental EVT-INE), "
        "que representan oferta que sale del mercado residencial."
    )

    kv1, kv2 = st.columns(2)
    with kv1:
        st.metric(f"IPV medio nacional ({año_max})",
                  _fmt(kpis["ipv_medio"], ".1f", " (base 2015=100)"),
                  _delta(kpis["ipv_medio"], kpis_ant["ipv_medio"],
                         ".1f", f" pts vs {año_max-1}"),
                  help="Índice de Precios de Vivienda del INE. Base 2015=100.")
    with kv2:
        vt  = kpis["viviendas_tur"]
        vtp = kpis_ant["viviendas_tur"]
        vt_str = f"{int(vt):,}".replace(",", ".") if vt and not _math.isnan(vt) else "—"
        if vt and vtp and not _math.isnan(vt) and not _math.isnan(vtp):
            pct_vt   = (vt - vtp) / abs(vtp) * 100
            delta_vt = f"{int(vt-vtp):+,}".replace(",", ".") + f" vs {año_max-1} ({pct_vt:+.1f}%)"
        else:
            delta_vt = None
        st.metric(f"Viviendas turísticas anunciadas en plataformas ({año_max})",
                  vt_str, delta_vt,
                  help="Stock EVT-INE: viviendas anunciadas en plataformas (estadística experimental). Oferta que sale del mercado residencial.")

    c1, c2 = st.columns(2)
    with c1:
        nac_ipv = panel.groupby("año")["ipv"].mean().reset_index()
        fig5 = px.line(nac_ipv, x="año", y="ipv", markers=True,
                       labels={"ipv": "Índice (base 2015=100)", "año": ""},
                       title="IPV medio nacional — precio de vivienda",
                       color_discrete_sequence=["#2CA02C"])
        _covid(fig5)
        st.plotly_chart(fig5, use_container_width=True)

    with c2:
        nac_vt = panel.groupby("año")["viviendas_turisticas"].sum().reset_index()
        fig6 = px.bar(nac_vt, x="año", y="viviendas_turisticas",
                      labels={"viviendas_turisticas": "Viviendas anunciadas en plataformas", "año": ""},
                      title="Stock de viviendas turísticas anunciadas en plataformas (EVT-INE)",
                      color_discrete_sequence=["#FF7F0E"])
        _covid(fig6)
        st.plotly_chart(fig6, use_container_width=True)

    st.caption(
        "⚠️ La EVT (Estadística de Viviendas Turísticas del INE) es una estadística experimental "
        "que estima el stock de viviendas anunciadas en plataformas de alojamiento. "
        "No es un registro oficial. Disponible desde 2020."
    )

    with st.expander("ℹ️ Sobre el indicador de precios de vivienda utilizado"):
        st.markdown("""
        El análisis utiliza el **Índice de Precios de Vivienda (IPV)** del INE (base 2015 = 100),
        que mide la evolución del precio de las transacciones de compraventa de vivienda libre.
        Es el indicador oficial de referencia para seguir la presión sobre el mercado residencial
        a nivel autonómico y nacional.

        Como extensión futura del TFM podría incorporarse el **Valor Tasado de Vivienda Libre**
        (Ministerio de Vivienda) para enriquecer el análisis con una segunda medida de precio.
        """)
