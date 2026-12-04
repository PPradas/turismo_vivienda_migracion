"""
Página: Explorador por CCAA
Muestra el patrón canónico (turismo + migración + vivienda) para la CCAA seleccionada.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import math as _math
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from src.data_loader import get_panel
from src.config import COVID_YEARS

st.set_page_config(page_title="Por CCAA", page_icon="📍", layout="wide")

st.title("📍 Explorador por Comunidad Autónoma")
st.markdown("Analiza cómo evolucionan conjuntamente **turismo, inmigración y vivienda** en cada territorio.")

panel = get_panel()

# ── Sidebar: filtros ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Filtros")
    ccaas = sorted(panel["ccaa"].dropna().unique())
    ccaa_sel = st.selectbox("Comunidad Autónoma", ccaas, index=ccaas.index("Cataluña") if "Cataluña" in ccaas else 0)

    años = sorted(panel["año"].dropna().unique())
    rango = st.slider("Rango de años", int(min(años)), int(max(años)),
                      (int(min(años)), int(max(años))))

df = panel[
    (panel["ccaa"] == ccaa_sel) &
    (panel["año"] >= rango[0]) & (panel["año"] <= rango[1])
].sort_values("año")

# ── Métricas de la CCAA ────────────────────────────────────────────────────────
st.subheader(f"📊 {ccaa_sel}")
año_ult = int(df["año"].max())
año_ant = año_ult - 1

row_ult = df[df["año"] == año_ult].iloc[0] if not df[df["año"] == año_ult].empty else None
row_ant = df[df["año"] == año_ant].iloc[0] if not df[df["año"] == año_ant].empty else None


def _get(row, col):
    if row is None:
        return None
    v = row.get(col)
    return None if v is None or (isinstance(v, float) and _math.isnan(v)) else v


def _delta(a, b, fmt, suffix=""):
    if a is None or b is None or b == 0:
        return None
    pct = (a - b) / abs(b) * 100
    return f"{a - b:+{fmt}}{suffix} ({pct:+.1f}%)"


# ── Fila 1: Turismo (total + hotel + apartamentos) ───────────────────────────
st.markdown("**🛎️ Turismo**")
c1, c2, c3 = st.columns(3)
with c1:
    v = _get(row_ult, "viajeros_total")
    vp = _get(row_ant, "viajeros_total")
    val_m  = v  / 1e6 if v  is not None else None
    prev_m = vp / 1e6 if vp is not None else None
    st.metric(
        f"Viajeros totales ({año_ult})",
        f"{val_m:.2f} M" if val_m is not None else "—",
        delta=_delta(val_m, prev_m, ".2f", " M"),
    )
with c2:
    v = _get(row_ult, "viajeros_hotel")
    vp = _get(row_ant, "viajeros_hotel")
    val_m  = v  / 1e6 if v  is not None else None
    prev_m = vp / 1e6 if vp is not None else None
    st.metric(
        f"Viajeros hoteleros ({año_ult})",
        f"{val_m:.2f} M" if val_m is not None else "—",
        delta=_delta(val_m, prev_m, ".2f", " M"),
    )
with c3:
    v = _get(row_ult, "viajeros_apart")
    vp = _get(row_ant, "viajeros_apart")
    val_m  = v  / 1e6 if v  is not None else None
    prev_m = vp / 1e6 if vp is not None else None
    st.metric(
        f"Viajeros apartamentos ({año_ult})",
        f"{val_m:.2f} M" if val_m is not None else "—",
        delta=_delta(val_m, prev_m, ".2f", " M"),
    )

# ── Fila 2: Migración + Vivienda ─────────────────────────────────────────────
st.markdown("**✈️ Migración · 🏠 Vivienda**")
c3, c4, c5 = st.columns(3)
with c3:
    v  = _get(row_ult, "flujo_inmigracion_ext")
    vp = _get(row_ant, "flujo_inmigracion_ext")
    st.metric(
        f"Saldo migratorio exterior ({año_ult})",
        f"{v:,.0f}" if v is not None else "—",
        delta=_delta(v, vp, ",.0f"),
    )
with c4:
    v  = _get(row_ult, "ipv")
    vp = _get(row_ant, "ipv")
    st.metric(
        f"IPV ({año_ult})",
        f"{v:.1f}" if v is not None else "—",
        delta=_delta(v, vp, ".1f"),
    )
with c5:
    v  = _get(row_ult, "viviendas_turisticas")
    vp = _get(row_ant, "viviendas_turisticas")
    vt_str  = f"{int(v):,}".replace(",", ".")  if v  is not None else "—"
    if v is not None and vp is not None and vp != 0:
        pct_vt   = (v - vp) / abs(vp) * 100
        delta_vt = f"{int(v - vp):+,}".replace(",", ".") + f" ({pct_vt:+.1f}%)"
    else:
        delta_vt = None
    st.metric(f"Viviendas turísticas ({año_ult})", vt_str, delta=delta_vt)

st.divider()

# ── Patrón canónico – gráfico triple eje ─────────────────────────────────────
st.subheader("Patrón canónico – las tres dimensiones en paralelo")

fig = go.Figure()

if "ipv" in df.columns:
    fig.add_trace(go.Scatter(
        x=df["año"], y=df["ipv"],
        name="IPV (vivienda)",
        mode="lines+markers",
        line=dict(color="#2CA02C", width=2),
        marker=dict(size=7),
    ))

if "viajeros_total" in df.columns:
    fig.add_trace(go.Scatter(
        x=df["año"], y=df["viajeros_total"] / 1e6,
        name="Viajeros totales (M)", yaxis="y2",
        mode="lines+markers",
        line=dict(color="#1F77B4", width=2, dash="dash"),
        marker=dict(size=7, symbol="square"),
    ))

if "flujo_inmigracion_ext" in df.columns:
    fig.add_trace(go.Scatter(
        x=df["año"], y=df["flujo_inmigracion_ext"] / 1e3,
        name="Saldo migratorio (k)", yaxis="y3",
        mode="lines+markers",
        line=dict(color="#FF7F0E", width=2, dash="dot"),
        marker=dict(size=7, symbol="diamond"),
    ))

for yr in COVID_YEARS:
    if rango[0] <= yr <= rango[1]:
        fig.add_vrect(x0=yr - 0.4, x1=yr + 0.4, fillcolor="red",
                      opacity=0.08, line_width=0)

fig.update_layout(
    title=f"Patrón canónico – {ccaa_sel}",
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
        title=dict(text="Saldo migr. (k)", font=dict(color="#FF7F0E")),
        tickfont=dict(color="#FF7F0E"),
        overlaying="y", side="right", anchor="free", position=0.94,
    ),
    legend=dict(orientation="h", y=-0.15),
    height=480,
    hovermode="x unified",
    margin=dict(r=60),
)
st.plotly_chart(fig, use_container_width=True)

# ── Tablas de datos ────────────────────────────────────────────────────────────
with st.expander("Ver tabla de datos de la CCAA"):
    cols_show = [c for c in [
        "año", "viajeros_hotel", "viajeros_apart", "viajeros_total",
        "pernoctaciones_hotel", "pernoctaciones_apart",
        "viviendas_turisticas", "plazas_turisticas",
        "flujo_inmigracion_ext", "saldo_migratorio_ext", "ipv", "covid",
    ] if c in df.columns]
    st.dataframe(
        df[cols_show].set_index("año").style.format("{:,.1f}", na_rep="—"),
        use_container_width=True,
    )

# ── Desviación respecto a la media nacional ────────────────────────────────────
st.divider()
st.subheader("Comparativa con la media nacional")


def _desviacion_pct(col):
    if col not in panel.columns:
        return None
    nac    = panel.groupby("año")[col].mean().rename("nacional")
    ccaa_s = df.set_index("año")[col].rename("ccaa")
    merged = pd.concat([nac, ccaa_s], axis=1).dropna()
    if merged.empty:
        return None
    merged["desv"] = (merged["ccaa"] - merged["nacional"]) / merged["nacional"] * 100
    return merged["desv"]


# Gráfico 1: Viajeros + Inmigración (escala grande)
fig2 = go.Figure()
for col, label, color in [
    ("viajeros_total",        "Viajeros totales",  "#1F77B4"),
    ("flujo_inmigracion_ext", "Inm. exterior",     "#FF7F0E"),
]:
    desv = _desviacion_pct(col)
    if desv is not None:
        fig2.add_trace(go.Bar(x=desv.index, y=desv.values, name=label,
                              marker_color=color))

fig2.add_hline(y=0, line_color="gray", line_dash="dot")
for yr in COVID_YEARS:
    if rango[0] <= yr <= rango[1]:
        fig2.add_vrect(x0=yr - 0.4, x1=yr + 0.4, fillcolor="red",
                       opacity=0.08, line_width=0)
fig2.update_layout(
    title=f"Turismo e inmigración — desviación vs media nacional (%)",
    yaxis_title="Desviación (%)", xaxis=dict(dtick=1),
    barmode="group", height=340,
    legend=dict(orientation="h", y=-0.25),
)
st.plotly_chart(fig2, use_container_width=True)

# Gráfico 2: IPV (escala propia, suele ser ±5-20%)
desv_ipv = _desviacion_pct("ipv")
if desv_ipv is not None:
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        x=desv_ipv.index, y=desv_ipv.values,
        name="IPV", marker_color="#2CA02C",
    ))
    fig3.add_hline(y=0, line_color="gray", line_dash="dot")
    fig3.update_layout(
        title=f"IPV — desviación vs media nacional (%)",
        yaxis_title="Desviación (%)", xaxis=dict(dtick=1),
        height=300,
        showlegend=False,
    )
    st.plotly_chart(fig3, use_container_width=True)

st.caption("Desviación porcentual respecto a la media de todas las CCAA en cada año. 0 = igual a la media nacional.")
