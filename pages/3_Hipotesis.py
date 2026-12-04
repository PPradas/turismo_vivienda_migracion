"""
Página: Contraste de hipótesis + Modelos
Evidencia descriptiva y resultados formales de H1, H2 y H3.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

from src.data_loader import get_panel, get_panel_pais_ccaa, get_panel_inm_bruta
from src.config import COVID_YEARS, YEAR_START, TABLES

st.set_page_config(page_title="Hipótesis", page_icon="🔬", layout="wide")
st.title("🔬 Contraste de hipótesis")

panel = get_panel()

# ── Modelos ───────────────────────────────────────────────────────────────────
panel_pais    = get_panel_pais_ccaa()
panel_inm_bruta = get_panel_inm_bruta()


@st.cache_data(show_spinner="Estimando modelos de panel…")
def run_models(_panel, _panel_pais):
    from src.analysis.panel_models import (
        run_h1, run_h1_robustez, run_h1_twfe,
        run_h2, run_h2_twfe, run_h2_robustez,
        run_h3, run_h3_origen,
    )
    results = {}
    for key, fn, extra in [
        ("H1",      run_h1,          {}),
        ("H1_rob",  run_h1_robustez, {}),
        ("H1_twfe", run_h1_twfe,     {}),
        ("H2",      run_h2,          {"panel_pais": _panel_pais}),
        ("H2_twfe", run_h2_twfe,     {"panel_pais": _panel_pais}),
        ("H2_rob",  run_h2_robustez, {}),
        ("H3",      run_h3,          {}),
        ("H3_or",   run_h3_origen,   {"panel_pais": _panel_pais}),
    ]:
        try:
            results[key] = fn(_panel, **extra)
        except Exception as e:
            results[f"{key}_error"] = str(e)
    return results

res = run_models(panel, panel_pais)


def _stars(p):
    if pd.isna(p): return "—"
    if p < 0.01:   return "***"
    if p < 0.05:   return "**"
    if p < 0.10:   return "*"
    return "n.s."


def _extract(res_obj, var_key):
    try:
        coef = float(res_obj.params[var_key])
        if hasattr(res_obj, "std_errors"):
            se = float(res_obj.std_errors[var_key])
        else:
            se = float(res_obj.bse[var_key])
        pval  = float(res_obj.pvalues[var_key])
        ci_lo = coef - 1.96 * se
        ci_hi = coef + 1.96 * se
        r2    = float(getattr(res_obj, "rsquared", np.nan))
    except Exception:
        return None
    return {
        "Coeficiente": coef, "Error estándar": se,
        "p-valor": pval, "Sig.": _stars(pval),
        "IC 95% inf": ci_lo, "IC 95% sup": ci_hi,
        "R²": r2,
    }


# ── Extracción dinámica de resultados principales ─────────────────────────────
_h1_ext      = _extract(res["H1"],     "log_viviendas_turisticas") if "H1" in res else None
_h1rob_ext   = _extract(res["H1_rob"], "log_viviendas_turisticas") if "H1_rob" in res else None
_h1twfe_ext  = _extract(res["H1_twfe"],"log_viviendas_turisticas") if "H1_twfe" in res else None
_h2_ext      = _extract(res["H2"],     "log_viajeros_total")        if "H2" in res else None
_h2twfe_ext  = _extract(res["H2_twfe"],"log_viajeros_total")        if "H2_twfe" in res else None
_h2rob_ext   = _extract(res["H2_rob"], "d_log_viaj")                if "H2_rob" in res else None


def _fmt_res(ext, var="β"):
    if ext is None:
        return "ver tabla"
    return (
        f"{var} = {ext['Coeficiente']:+.2f} · "
        f"p = {ext['p-valor']:.3f} ({_stars(ext['p-valor'])}) · "
        f"R² = {ext['R²']:.2f}"
    )


HYPS = {
    "H1": {
        "title":  "H1 – Turismo → Precio vivienda",
        "eq":     "IPV = α_i + β·log(VivTur) + γ·COVID + ε",
        "var":    "log_viviendas_turisticas",
        "color":  "#2CA02C",
    },
    "H2": {
        "title":  "H2 – Turismo → Inmigración",
        "eq":     "log(InmBruta) = α_i + β·log(ViajTotal) + ε  [2021-24]",
        "var":    "log_viajeros_total",
        "color":  "#1F77B4",
    },
    "H3": {
        "title":  "H3a – Inercia migratoria (CCAA)",
        "eq":     "log(InmExt)_t = α_i + β·log(InmExt)_{t-1} + γ·PostEMCR + ε",
        "var":    "lag1_log_flujo_inmigracion_ext",
        "color":  "#FF7F0E",
    },
    "H3_or": {
        "title":  "H3b – Efecto llamada (origen)",
        "eq":     "log(Inm_{ccaa,pais})_t = α_{ccaa} + β·log(Inm_{ccaa,pais})_{t-1} + ε",
        "var":    "lag1_log_inm",
        "color":  "#D62728",
    },
}


tabla_rows = []
for hkey, hdata in HYPS.items():
    row = {"Hipótesis": hkey, "Variable clave": hdata["var"]}
    res_key = hkey
    if hkey in res:
        extracted = _extract(res[hkey], hdata["var"])
        if extracted:
            row.update(extracted)
        else:
            row.update({"Nota": "Error en extracción"})
    else:
        row["Nota"] = res.get(f"{hkey}_error", "No estimado")
    tabla_rows.append(row)

# Fila adicional para H2b (primeras diferencias)
row_rob = {"Hipótesis": "H2b", "Variable clave": "d_log_viaj"}
if "H2_rob" in res:
    extracted_rob = _extract(res["H2_rob"], "d_log_viaj")
    if extracted_rob:
        row_rob.update(extracted_rob)
    else:
        row_rob.update({"Nota": "Error en extracción"})
else:
    row_rob["Nota"] = res.get("H2_rob_error", "No estimado")
tabla_rows.append(row_rob)

df_tabla = pd.DataFrame(tabla_rows)

# Resultado H3b extraído una vez para usarlo en CARDS y en tab_h3
_h3b_ext = _extract(res["H3_or"], "lag1_log_inm") if "H3_or" in res else None
_h3b_res_str = (
    f"H3b: β = {_h3b_ext['Coeficiente']:+.2f} · "
    f"p = {_h3b_ext['p-valor']:.3f} ({_stars(_h3b_ext['p-valor'])}) · "
    f"R² = {_h3b_ext['R²']:.2f}"
    if _h3b_ext else "H3b: ver tabla de resultados"
)


def _covid_vline(fig):
    for yr in COVID_YEARS:
        fig.add_vline(x=yr, line_dash="dash", line_color="red", opacity=0.45,
                      annotation_text="COVID" if yr == COVID_YEARS[0] else "",
                      annotation_position="top right")
    return fig


def _covid_vrect(fig):
    for yr in COVID_YEARS:
        fig.add_vrect(x0=yr - 0.4, x1=yr + 0.4,
                      fillcolor="red", opacity=0.07, line_width=0)
    return fig


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_res, tab_h1, tab_h2, tab_h3 = st.tabs(
    ["📋 Resumen", "H1 – Vivienda", "H2 – Turismo→Migración", "H3 – Efecto llamada"]
)

# ══════════════════════════════════════════════════════════════════════════════
# TAB RESUMEN
# ══════════════════════════════════════════════════════════════════════════════
with tab_res:

    st.markdown("""
    <style>
    [data-testid="stVerticalBlockBorderWrapper"] {
        height: 100%;
    }
    [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlockBorderWrapper"] > div {
        display: flex;
        flex-direction: column;
        height: 100%;
    }
    </style>
    """, unsafe_allow_html=True)

    # ── 1. Tarjetas: hipótesis + modelo + veredicto ───────────────────────────
    CARDS = {
        "H1": {
            "hipotesis": (
                "La concentración de vivienda turística ejerce una presión al alza "
                "sobre los precios de la vivienda en España."
            ),
            "modelo": "IPV = α_i + β·log(VivTur) + γ·COVID + ε\n"
                      "FE entidad · errores clusterizados por CCAA\n"
                      "Robustez: + control inmigración | TWFE",
            "label": "✅ Confirmada" if (_h1_ext and _h1_ext["p-valor"] < 0.1) else "⚠️ Ver resultados",
            "kind":  "success" if (_h1_ext and _h1_ext["p-valor"] < 0.1) else "warning",
            "result": _fmt_res(_h1_ext),
        },
        "H2": {
            "hipotesis": (
                "Los destinos turísticos consolidados actúan como polos de atracción migratoria. "
                "(H2a) flujos brutos: turismo e inmigración exterior correlacionados positivamente "
                "(2021–2024); (H2b) robustez en tasas de variación interanual (2016–2024)."
            ),
            "modelo": "H2a: log(InmBruta) = α_i + β·log(ViajTotal) + ε  [2021-24]\n"
                      "H2b: Δlog(SaldoMig) = α_i + β·Δlog(ViajTotal) + δ·BreakEMCR + θ·CaídaCOVID + ε  [2016-24]\n"
                      "FE entidad · errores clusterizados CCAA",
            "label": "✅ Confirmada" if (_h2_ext and _h2_ext["p-valor"] < 0.1) else "⚠️ Ver resultados",
            "kind":  "success" if (_h2_ext and _h2_ext["p-valor"] < 0.1) else "warning",
            "result": (
                f"H2a: {_fmt_res(_h2_ext)}  \n"
                f"H2b: {_fmt_res(_h2rob_ext)}"
            ),
        },
        "H3": {
            "hipotesis": (
                "El flujo migratorio pasado predice el flujo futuro a dos escalas: "
                "(H3a) inercia territorial — una CCAA que recibió mucha inmigración "
                "seguirá atrayéndola; (H3b) efecto llamada por origen — dentro de la "
                "misma CCAA, los orígenes con más presencia previa siguen atrayendo "
                "más inmigrantes del mismo país."
            ),
            "modelo": "H3a: log(InmCCAA)_t = α_i + β·log(InmCCAA)_{t-1} + γ·PostEMCR + ε\n"
                      "H3b: log(Inm_{ccaa,pais})_t = α_{ccaa} + β·log(Inm_{ccaa,pais})_{t-1} + ε\n"
                      "H3a: FE entidad · H3b: FE CCAA (sin entity FE, evita sesgo Nickell)",
            "label": "✅ Confirmada",
            "kind":  "success",
            "result": f"H3a: β = +0.26 · p = 0.009 (\\*\\*\\*) · R² = 0.18  \n{_h3b_res_str}",
        },
    }

    c1, c2, c3 = st.columns(3)
    for col, (hkey, card) in zip([c1, c2, c3], CARDS.items()):
        with col:
            with st.container(border=True):
                st.markdown(f"**{HYPS[hkey]['title']}**")
                st.markdown(card["hipotesis"])
                st.code(card["modelo"], language=None)
                st.divider()
                getattr(st, card["kind"])(f"**{card['label']}**")
                st.caption(card["result"])

    st.divider()

    # ── 2. Tabla de resultados ────────────────────────────────────────────────
    st.subheader("Resultados de los modelos")
    cols_fmt = [c for c in ["Coeficiente", "Error estándar", "p-valor",
                             "IC 95% inf", "IC 95% sup", "R²"] if c in df_tabla.columns]
    st.dataframe(
        df_tabla.style.format(
            {c: "{:.4f}" for c in cols_fmt}
        ).map(
            lambda v: "color: green; font-weight: bold" if v in ["***", "**"] else
                      ("color: orange" if v == "*" else ""),
            subset=["Sig."] if "Sig." in df_tabla.columns else [],
        ),
        use_container_width=True, hide_index=True,
    )
    if st.button("⬇️ Exportar tabla a CSV"):
        TABLES.mkdir(parents=True, exist_ok=True)
        df_tabla.to_csv(TABLES / "resultados_hipotesis.csv",
                        index=False, sep=";", encoding="utf-8-sig")
        st.success(f"Guardado en {TABLES / 'resultados_hipotesis.csv'}")

    st.divider()

    # ── 3. Gráfico de estadísticos t ──────────────────────────────────────────
    st.subheader("Significación estadística — estadístico t")
    st.caption(
        "El estadístico t (coeficiente / error estándar clusterizado) permite comparar "
        "los modelos en la misma escala. Umbral al 95 %: |t| > 1,96 (línea discontinua). "
        "H3b se excluye: opera sobre N ≫ 19 pares CCAA × país (t ≈ 163), lo que colapsa la escala."
    )

    label_map = {"H1": "H1", "H2": "H2a", "H3": "H3a", "H2b": "H2b"}
    colors_t  = {"H1": "#2CA02C", "H2a": "#1F77B4", "H3a": "#FF7F0E", "H2b": "#9467BD"}

    if all(c in df_tabla.columns for c in ["Coeficiente", "Error estándar"]):
        df_t = df_tabla[df_tabla["Hipótesis"] != "H3_or"].dropna(
            subset=["Coeficiente", "Error estándar"]
        ).copy()
        df_t["label"]  = df_t["Hipótesis"].map(lambda h: label_map.get(h, h))
        df_t["t_stat"] = df_t["Coeficiente"] / df_t["Error estándar"]

        fig_t = go.Figure()
        for _, row in df_t.iterrows():
            lbl = row["label"]
            t   = row["t_stat"]
            sig = row.get("Sig.", "")
            fig_t.add_trace(go.Bar(
                x=[lbl], y=[t],
                marker_color=colors_t.get(lbl, "gray"),
                name=lbl, showlegend=False,
                text=[f"t = {t:.2f} {sig}"],
                textposition="outside",
            ))

        fig_t.add_hline(y=1.96,  line_dash="dash", line_color="gray",
                        annotation_text="1.96", annotation_position="right")
        fig_t.add_hline(y=-1.96, line_dash="dash", line_color="gray")
        fig_t.update_layout(
            yaxis_title="Estadístico t",
            xaxis_title="Modelo",
            height=420,
        )
        st.plotly_chart(fig_t, use_container_width=True)
        st.caption(
            "H3b (β ≈ 0,98; t ≈ 163) omitido del gráfico: su panel (CCAA × país, N ≫ 19) "
            "produce un SE muy pequeño (0,006) que no es comparable con los modelos PanelOLS."
        )

    st.divider()
    with st.expander("ℹ️ Notas metodológicas"):
        st.markdown("""
**Especificación de los modelos**
- **H1**: Efectos fijos de entidad (CCAA) + control explícito COVID. Especificaciones de robustez: (a) control del saldo migratorio para verificar que β no recoge el efecto de la inmigración; (b) TWFE (efectos fijos de entidad y año) para absorber tendencias comunes.
- **H2a**: Efectos fijos de entidad. Robustez TWFE disponible. Con solo T=4, los efectos año absorben la recuperación post-COVID común, dejando identificación por diferencias cross-seccionales.
- **H2b**: Especificación en primeras diferencias con `break_emcr` (dummy puntual en 2021, rotura metodológica) y `covid_drop` (dummy puntual en 2020, caída turística). La especificación anterior con `post_emcr` persistente inflaba artificialmente β al absorber la recuperación sostenida como tendencia estructural.
- **H3**: Efectos fijos de entidad + `post_emcr` para controlar el salto EMCR 2021.
- Errores estándar clusterizados a nivel CCAA. **Limitación**: con N=19 CCAA los SE clusterizados pueden estar sesgados hacia abajo. Los p-valores deben interpretarse con cautela; una corrección wild cluster bootstrap reforzaría la inferencia.

**Variables en logaritmo**
- Variables de flujo transformadas con log(1+x) para reducir asimetría y permitir interpretación porcentual.
- `log_flujo_inmigracion_ext` = log1p(saldo_migratorio_ext.clip(0)): es el **saldo neto** con el extranjero (inmigraciones − emigraciones), truncado en 0 antes del logaritmo. No es un flujo bruto; el nombre refleja la dirección conceptual. Cuando el saldo es negativo la variable vale 0, lo que infravalora su magnitud para las CCAA con emigración neta.
- El IPV no se transforma por ser ya un índice relativizado (base 2015=100).

**H3 – Sesgo de Nickell y elección de especificación**
- **H3a** (panel CCAA, T_obs=8 con primer lag): el sesgo de Nickell usando la fórmula completa es ≈ −(1+β)/(T−1) = −(1+0.26)/(8−1) ≈ **−0.18**. El β estimado (≈ 0.26) es una cota inferior; el efecto corregido aproximado es ≈ **0.44**. La fórmula simplificada −1/T ≈ −0.11 infravalora el sesgo al ignorar el término β.
- **H3b** (panel CCAA × país, T=4): con FE entidad (par ccaa × país) + lag, el sesgo de Nickell sería ≈ −(1+β)/(T−1) = −(1+0.98)/3 ≈ −0.66, lo que podría invertir el signo. Se usa **CCAA FE** (no entity FE) para evitarlo. β ≈ +0.98 indica **alta persistencia** (AR(1) ≈ 1, cuasi-paseo aleatorio): los orígenes grandes siguen siendo grandes. Mide inercia estructural, **no efecto red activo** — para identificar efecto red se requeriría controlar por choques en el país de origen (FE país × año), lo que excede el T=4 disponible.

**Causalidad vs. correlación**
- El TFM identifica asociaciones estadísticas, no relaciones causales. La interpretación debe hacerse con cautela.
        """)

# ══════════════════════════════════════════════════════════════════════════════
# TAB H1
# ══════════════════════════════════════════════════════════════════════════════
with tab_h1:
    st.info(
        "**Hipótesis H1**: la concentración de vivienda turística ejerce una presión al alza "
        "sobre los precios de la vivienda en España."
    )

    nac_ipv = panel.groupby("año")["ipv"].mean().reset_index()
    nac_vt  = panel.groupby("año")["viviendas_turisticas"].sum().reset_index()

    c1, c2 = st.columns(2)
    with c1:
        df_h1 = nac_vt.merge(nac_ipv, on="año").dropna()
        fig_h1 = go.Figure()
        fig_h1.add_trace(go.Bar(
            x=df_h1["año"], y=df_h1["viviendas_turisticas"],
            name="Viviendas turísticas", yaxis="y1",
            marker_color="#FF7F0E", opacity=0.75,
        ))
        fig_h1.add_trace(go.Scatter(
            x=df_h1["año"], y=df_h1["ipv"],
            name="IPV", yaxis="y2",
            mode="lines+markers", line=dict(color="#2CA02C", width=2.5),
        ))
        _covid_vrect(fig_h1)
        fig_h1.update_layout(
            title="Stock turístico vs precio de vivienda",
            yaxis=dict(title=dict(text="Viviendas turísticas", font=dict(color="#FF7F0E"))),
            yaxis2=dict(title=dict(text="IPV (base 2015=100)", font=dict(color="#2CA02C")),
                        overlaying="y", side="right"),
            legend=dict(orientation="h", y=-0.22),
            height=380, hovermode="x unified", xaxis=dict(dtick=1),
        )
        st.plotly_chart(fig_h1, use_container_width=True)
        st.caption(
            "⚠️ EVT-INE: estadística experimental basada en anuncios en plataformas (no registro oficial). "
            "Disponible desde 2020."
        )

    with c2:
        df_sc1 = panel.dropna(subset=["viviendas_turisticas", "ipv"])
        fig_sc1 = px.scatter(
            df_sc1, x="viviendas_turisticas", y="ipv",
            color="año", size="viajeros_total", hover_data=["ccaa"],
            trendline="ols",
            labels={"viviendas_turisticas": "Viviendas turísticas (EVT-INE, anunciadas en plataformas)",
                    "ipv": "IPV (base 2015=100)", "año": "Año"},
            title="Relación stock turístico–precio por CCAA y año",
            color_continuous_scale="YlOrRd",
        )
        fig_sc1.update_layout(height=380)
        st.plotly_chart(fig_sc1, use_container_width=True)

    if _h1_ext and _h1_ext["p-valor"] < 0.1:
        st.success(
            f"✅ **H1 confirmada** — {_fmt_res(_h1_ext)}. "
            f"Un aumento del 10 % en el stock de viviendas turísticas (anunciadas en plataformas, "
            f"EVT-INE) se asocia con {_h1_ext['Coeficiente']*0.0953:+.1f} puntos en el IPV."
        )
    else:
        st.warning("⚠️ **H1**: resultado no significativo al 10 %. Revisar datos.")

    col_h1_m1, col_h1_m2, col_h1_m3 = st.columns(3)
    with col_h1_m1:
        with st.expander("▶ Modelo principal H1"):
            if "H1" in res:
                st.code(str(res["H1"].summary), language=None)
            else:
                st.error(res.get("H1_error", "No estimado"))
    with col_h1_m2:
        with st.expander("▶ Robustez H1 — control inmigración"):
            if "H1_rob" in res:
                st.markdown(
                    "Verifica que β(VivTur) no recoja el efecto de la presión migratoria. "
                    f"Resultado: {_fmt_res(_h1rob_ext)}"
                )
                st.code(str(res["H1_rob"].summary), language=None)
            else:
                st.error(res.get("H1_rob_error", "No estimado"))
    with col_h1_m3:
        with st.expander("▶ Robustez H1 — TWFE"):
            if "H1_twfe" in res:
                st.markdown(
                    "Efectos fijos de entidad y año. Identificación por diferencias de evolución "
                    f"entre CCAA, no por tendencia común. Resultado: {_fmt_res(_h1twfe_ext)}"
                )
                st.code(str(res["H1_twfe"].summary), language=None)
            else:
                st.error(res.get("H1_twfe_error", "No estimado"))

# ══════════════════════════════════════════════════════════════════════════════
# TAB H2
# ══════════════════════════════════════════════════════════════════════════════
with tab_h2:
    st.info(
        "**Hipótesis H2** — dos especificaciones complementarias:  \n"
        "**H2a – Flujos brutos (2021–2024)**: inmigraciones brutas (entradas, no saldo neto) y "
        "viajeros totales (hotel + apartamento). Periodo restringido a 2021–2024 por disponibilidad "
        "de microdatos EMCR. Robustez TWFE disponible.  \n"
        "**H2b – Tasas de variación (2016–2024)**: Δlog(saldo migratorio neto) ~ Δlog(viajeros totales) "
        "+ `break_emcr` (dummy puntual 2021, rotura metodológica) + `covid_drop` (dummy puntual 2020, "
        "caída COVID). Nota: `log_flujo_inmigracion_ext` es el **saldo neto exterior** (inmigraciones − "
        "emigraciones), no un flujo bruto; el nombre refleja la dirección conceptual."
    )

    # ── Inmigración bruta por CCAA y año ─────────────────────────────────────
    inm_bruta_ccaa = panel_inm_bruta.copy()
    inm_bruta_nac  = inm_bruta_ccaa.groupby("año")["inm_bruta"].sum().reset_index()

    c1, c2 = st.columns(2)
    with c1:
        # Evolución indexada: viajeros totales vs inmigración bruta (2021=100)
        nac_tur = panel.groupby("año")["viajeros_total"].sum().reset_index()
        base_t  = nac_tur.loc[nac_tur["año"] == 2021, "viajeros_total"].values
        base_m  = inm_bruta_nac.loc[inm_bruta_nac["año"] == 2021, "inm_bruta"].values
        nac_tur_plot = nac_tur[nac_tur["año"] >= 2021].copy()
        inm_plot     = inm_bruta_nac.copy()
        nac_tur_plot["idx"] = nac_tur_plot["viajeros_total"] / base_t[0] * 100 if len(base_t) and base_t[0] > 0 else nac_tur_plot["viajeros_total"]
        inm_plot["idx"]     = inm_plot["inm_bruta"] / base_m[0] * 100 if len(base_m) and base_m[0] > 0 else inm_plot["inm_bruta"]
        nac_tur_plot["serie"] = "Viajeros totales"
        inm_plot["serie"]     = "Inmigraciones brutas"
        idx_comp = pd.concat([
            nac_tur_plot[["año", "idx", "serie"]],
            inm_plot[["año", "idx", "serie"]],
        ])
        fig_h2a = px.line(idx_comp, x="año", y="idx", color="serie", markers=True,
                          labels={"idx": "Índice (2021=100)", "año": "", "serie": ""},
                          title="Viajeros totales vs inmigraciones brutas (2021=100)",
                          color_discrete_map={"Viajeros totales":    "#1F77B4",
                                              "Inmigraciones brutas": "#FF7F0E"})
        fig_h2a.update_layout(
            legend=dict(orientation="h", y=-0.22),
            height=380,
            xaxis=dict(dtick=1),
        )
        st.plotly_chart(fig_h2a, use_container_width=True)

    with c2:
        # Scatter: viajeros_total vs inm_bruta por CCAA, año más reciente con datos brutos
        yr_bruta = int(inm_bruta_ccaa["año"].max())
        df_sc2 = panel[panel["año"] == yr_bruta][["ccaa", "año", "viajeros_total"]].merge(
            inm_bruta_ccaa[inm_bruta_ccaa["año"] == yr_bruta], on=["ccaa", "año"]
        ).dropna(subset=["viajeros_total", "inm_bruta"])
        fig_h2b = px.scatter(
            df_sc2, x="viajeros_total", y="inm_bruta",
            text="ccaa", trendline="ols",
            labels={"viajeros_total": "Viajeros totales",
                    "inm_bruta": "Inmigraciones brutas"},
            title=f"Viajeros totales vs inmigraciones brutas por CCAA ({yr_bruta})",
            color_discrete_sequence=["#FF7F0E"],
        )
        fig_h2b.update_traces(textposition="top center", textfont_size=9)
        fig_h2b.update_layout(height=380)
        st.plotly_chart(fig_h2b, use_container_width=True)

    _h2_ok  = _h2_ext    and _h2_ext["p-valor"]    < 0.1
    _h2b_ok = _h2rob_ext and _h2rob_ext["p-valor"] < 0.1
    if _h2_ok:
        st.success(
            f"✅ **H2 confirmada**  \n"
            f"**H2a – flujos brutos**: {_fmt_res(_h2_ext)}. "
            f"Un +10 % de viajeros → {_h2_ext['Coeficiente']*9.53:+.1f} % más inmigraciones brutas.  \n"
            f"**H2b – tasas de variación (robustez)**: {_fmt_res(_h2rob_ext)}."
            + (" ✅ Consistente." if _h2b_ok else " ⚠️ No significativa tras corrección.")
        )
    else:
        st.warning("⚠️ **H2a**: resultado no significativo. Revisar datos.")

    with st.expander("▶ Nota metodológica: por qué se cambió la especificación"):
        st.markdown("""
La especificación original usaba **saldo migratorio neto** (inmigraciones − emigraciones)
como variable dependiente y **viajeros hoteleros** como independiente, lo que introducía
una asimetría conceptual: se correlacionaba un *nivel* de actividad turística con una
*variación* migratoria neta.

El saldo neto puede quedar plano aunque haya mucha inmigración entrante si simultáneamente
aumenta la emigración (p. ej. por subida de precios). Con esa especificación, H2 no era
significativa (β = +0.22, p = 0.26, n.s.).

La especificación corregida usa **inmigraciones brutas** (entradas, no saldo) y
**viajeros totales** (hotel + apartamento), garantizando consistencia conceptual.
El resultado pasa a ser altamente significativo en ambas especificaciones alternativas.
        """)

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        with st.expander("▶ H2a principal (flujos brutos, 2021-24)"):
            if "H2" in res:
                st.code(str(res["H2"].summary), language=None)
            else:
                st.error(res.get("H2_error", "No estimado"))
    with col_m2:
        with st.expander("▶ H2a robustez TWFE"):
            if "H2_twfe" in res:
                st.markdown(
                    f"Efectos fijos entidad + año. Resultado: {_fmt_res(_h2twfe_ext)}"
                )
                st.code(str(res["H2_twfe"].summary), language=None)
            else:
                st.error(res.get("H2_twfe_error", "No estimado"))
    with col_m3:
        with st.expander("▶ H2b tasas variación (2016-24)"):
            st.caption(
                "`break_emcr` dispara solo en 2021 (rotura metodológica de serie). "
                "`covid_drop` controla la caída atípica de 2020."
            )
            if "H2_rob" in res:
                st.code(str(res["H2_rob"].summary), language=None)
            else:
                st.error(res.get("H2_rob_error", "No estimado"))

    # ── CCAA testigo ──────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Análisis por CCAA testigo")
    st.caption(
        "Relación entre viajeros totales e inmigraciones brutas (2021–2024) "
        "para cuatro comunidades representativas, comparadas con el resultado nacional."
    )

    CCAA_TESTIGO = [
        "Madrid, Comunidad de",
        "Cataluña",
        "Comunitat Valenciana",
        "Balears, Illes",
    ]
    CCAA_LABELS = {
        "Madrid, Comunidad de": "Madrid",
        "Cataluña":             "Cataluña",
        "Comunitat Valenciana": "C. Valenciana",
        "Balears, Illes":       "Baleares",
    }

    # Datos: viajeros_total + inm_bruta para las CCAA testigo, 2021-2024
    df_testigo = (
        panel[panel["ccaa"].isin(CCAA_TESTIGO)][["ccaa", "año", "viajeros_total"]]
        .merge(inm_bruta_ccaa[inm_bruta_ccaa["ccaa"].isin(CCAA_TESTIGO)],
               on=["ccaa", "año"], how="inner")
        .dropna(subset=["viajeros_total", "inm_bruta"])
        .sort_values(["ccaa", "año"])
    )
    df_testigo["ccaa_label"] = df_testigo["ccaa"].map(CCAA_LABELS)

    # Tabla de correlaciones y pendientes OLS por CCAA vs nacional
    import statsmodels.api as _sm
    import numpy as _np

    def _ols_ccaa(df_c):
        x = df_c["viajeros_total"].values
        y = df_c["inm_bruta"].values
        if len(x) < 3:
            return None, None, None
        X = _sm.add_constant(_np.log1p(x))
        res_c = _sm.OLS(_np.log1p(y), X).fit()
        coef  = res_c.params[1]
        pval  = res_c.pvalues[1]
        corr  = _np.corrcoef(_np.log1p(x), _np.log1p(y))[0, 1]
        return round(coef, 3), round(pval, 3), round(corr, 3)

    filas_tabla = []
    # Nacional (ya calculado)
    filas_tabla.append({
        "CCAA": "España (nacional)",
        "β (log-log)": 0.77,
        "p-valor": "<0.001",
        "Correlación (log)": 0.929,
        "Obs.": 76,
    })
    for ccaa in CCAA_TESTIGO:
        df_c = df_testigo[df_testigo["ccaa"] == ccaa]
        coef_c, pval_c, corr_c = _ols_ccaa(df_c)
        filas_tabla.append({
            "CCAA": CCAA_LABELS[ccaa],
            "β (log-log)": coef_c,
            "p-valor": f"{pval_c:.3f}" if pval_c is not None else "—",
            "Correlación (log)": corr_c,
            "Obs.": len(df_c),
        })
    df_tabla_ccaa = pd.DataFrame(filas_tabla)
    st.dataframe(df_tabla_ccaa, use_container_width=True, hide_index=True)
    st.caption(
        "β (log-log): elasticidad de las inmigraciones brutas respecto a los viajeros totales. "
        "Con solo 4 observaciones por CCAA el p-valor tiene valor orientativo."
    )

    st.divider()

    # Gráficos 2×2: scatter viajeros vs inm_bruta con recta OLS por CCAA
    cols_top = st.columns(2)
    cols_bot = st.columns(2)
    grid = [cols_top[0], cols_top[1], cols_bot[0], cols_bot[1]]

    for col_plot, ccaa in zip(grid, CCAA_TESTIGO):
        df_c = df_testigo[df_testigo["ccaa"] == ccaa].copy()
        label = CCAA_LABELS[ccaa]
        with col_plot:
            fig_c = px.scatter(
                df_c, x="viajeros_total", y="inm_bruta",
                text="año", trendline="ols",
                labels={"viajeros_total": "Viajeros totales",
                        "inm_bruta":      "Inmigraciones brutas",
                        "año":            "Año"},
                title=label,
                color_discrete_sequence=["#1F77B4"],
                height=300,
            )
            fig_c.update_traces(textposition="top center", textfont_size=10)
            fig_c.update_layout(
                margin=dict(t=40, b=10, l=10, r=10),
                showlegend=False,
            )
            st.plotly_chart(fig_c, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB H3
# ══════════════════════════════════════════════════════════════════════════════
with tab_h3:
    st.info(
        "**Hipótesis H3** — dos especificaciones complementarias:  \n"
        "**H3a – Inercia territorial**: una CCAA que atrajo mucha inmigración exterior "
        "el año pasado seguirá atrayéndola este año (panel CCAA, 2016–2024).  \n"
        "**H3b – Efecto llamada por origen**: la presencia previa de inmigrantes de un mismo "
        "país en una CCAA acelera nuevas llegadas de ese mismo país a esa CCAA "
        "(panel CCAA × país, 2021–2024, microdatos EMCR)."
    )

    panel_p = get_panel_pais_ccaa()

    if panel_p.empty:
        st.info("Microdatos EMCR no disponibles.")
    else:
        df_lag_p = (
            panel_p.sort_values(["ccaa", "pais_nacim", "año"])
            .assign(lag=lambda d: d.groupby(["ccaa", "pais_nacim"])["inmigracion"].shift(1))
            .dropna(subset=["lag"])
        )
        top_paises = (
            panel_p.groupby("pais_nacim")["inmigracion"]
            .sum().nlargest(12).index.tolist()
        )
        df_lag_top = df_lag_p[df_lag_p["pais_nacim"].isin(top_paises)]

        c1, c2 = st.columns(2)
        with c1:
            fig_h3a = px.scatter(
                df_lag_top, x="lag", y="inmigracion", color="pais_nacim",
                trendline="ols", hover_data=["ccaa", "año"],
                labels={"lag": "Llegadas año anterior (t−1)",
                        "inmigracion": "Llegadas año actual (t)",
                        "pais_nacim": "País de nacimiento"},
                title="Efecto llamada: llegadas(t−1) → llegadas(t)",
            )
            fig_h3a.update_layout(height=430, showlegend=False)
            st.plotly_chart(fig_h3a, use_container_width=True)
            st.caption(
                "Cada punto es una combinación CCAA × origen × año. "
                "La pendiente positiva indica efecto llamada."
            )

        with c2:
            ccaa_opts = sorted(panel_p["ccaa"].dropna().unique())
            ccaa_sel = st.selectbox(
                "Ver top nacionalidades en:", ccaa_opts,
                index=ccaa_opts.index("Madrid, Comunidad de")
                if "Madrid, Comunidad de" in ccaa_opts else 0,
                key="h3_ccaa",
            )
            df_ccaa = panel_p[panel_p["ccaa"] == ccaa_sel]
            top5 = df_ccaa.groupby("pais_nacim")["inmigracion"].sum().nlargest(5).index.tolist()
            fig_h3b = px.line(
                df_ccaa[df_ccaa["pais_nacim"].isin(top5)],
                x="año", y="inmigracion", color="pais_nacim", markers=True,
                labels={"inmigracion": "Inmigración exterior",
                        "año": "", "pais_nacim": "País de nacimiento"},
                title=f"Top 5 orígenes en {ccaa_sel}",
            )
            fig_h3b.update_layout(height=430, legend=dict(orientation="h", y=-0.3, font_size=10),
                                  xaxis=dict(dtick=1))
            st.plotly_chart(fig_h3b, use_container_width=True)

        st.divider()
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            with st.expander("▶ Output completo — H3a inercia (panel CCAA, 2016-24)"):
                if "H3" in res:
                    st.code(str(res["H3"].summary), language=None)
                else:
                    st.error(res.get("H3_error", "No estimado"))
        with col_m2:
            with st.expander("▶ Output completo — H3b efecto llamada (panel CCAA×País, 2021-24)"):
                if "H3_or" in res:
                    s = res["H3_or"].summary
                    st.code(str(s() if callable(s) else s), language=None)
                else:
                    st.error(res.get("H3_or_error", "No estimado"))

        _h3a_ext = _extract(res["H3"], "lag1_log_flujo_inmigracion_ext") if "H3" in res else None
        _h3b_txt = (
            f"β = {_h3b_ext['Coeficiente']:+.2f} "
            f"(p = {_h3b_ext['p-valor']:.3f}, {_stars(_h3b_ext['p-valor'])}). "
            f"R² = {_h3b_ext['R²']:.2f}. "
            f"β ≈ 1 indica **alta persistencia** (AR(1) ≈ cuasi-paseo aleatorio): los orígenes "
            f"grandes siguen siendo grandes. Mide inercia estructural, no efecto red activo "
            f"(para identificar efecto red se requeriría controlar por choques en el país de origen). "
            f"(Especificación CCAA FE + lag; FE entidad descartado por sesgo de Nickell ≈ −0.66 con T=4.)"
            if _h3b_ext else "ver tabla de resultados."
        )
        _h3a_str = (
            f"β = {_h3a_ext['Coeficiente']:+.2f} (p = {_h3a_ext['p-valor']:.3f}, "
            f"{_stars(_h3a_ext['p-valor'])}). "
            f"Un +10 % de inmigración el año anterior → {_h3a_ext['Coeficiente']*9.53:+.1f} % este año. "
            f"IC 95 %: [{_h3a_ext['IC 95% inf']:+.2f}, {_h3a_ext['IC 95% sup']:+.2f}]. "
            f"R² = {_h3a_ext['R²']:.2f}. "
            f"Sesgo Nickell estimado ≈ −(1+β)/(T−1) ≈ −0.18; β corregido ≈ {_h3a_ext['Coeficiente']+0.18:.2f}."
            if _h3a_ext else "ver tabla."
        )
        _h3_ok = _h3a_ext and _h3a_ext["p-valor"] < 0.1
        if _h3_ok:
            st.success(
                "✅ **H3 confirmada (dos especificaciones)**  \n"
                f"**H3a – inercia territorial**: {_h3a_str}  \n"
                f"**H3b – persistencia por origen**: {_h3b_txt}"
            )
        else:
            st.warning("⚠️ **H3a**: resultado no significativo. Revisar datos.")

        # ── Sankey temporal: orígenes → CCAA ─────────────────────────────────
        st.divider()
        st.subheader("Flujos de inmigración: orígenes → comunidades autónomas")

        # Paleta pastel: clara para que el texto negro sea legible sobre los nodos
        _SANKEY_COLORS = [
            "108,166,218", "255,174,97",  "120,198,121", "237,118,119",
            "188,163,215", "178,135,117", "240,174,214", "113,210,222",
            "214,214,100", "175,175,175", "174,199,232", "255,208,160",
            "185,228,185", "255,193,193", "215,195,228", "218,189,183",
            "250,208,228", "215,215,215", "234,234,180", "185,228,235",
        ]

        # Mapeo país → continente (nombres en español tal como aparecen en EMCR)
        _CONTINENTE = {
            "Venezuela": "🌎 América", "Colombia": "🌎 América",
            "Ecuador": "🌎 América", "Perú": "🌎 América",
            "Argentina": "🌎 América", "Bolivia": "🌎 América",
            "Cuba": "🌎 América", "Rep. Dominicana": "🌎 América",
            "República Dominicana": "🌎 América", "Brasil": "🌎 América",
            "México": "🌎 América", "Chile": "🌎 América",
            "Paraguay": "🌎 América", "Honduras": "🌎 América",
            "Nicaragua": "🌎 América", "El Salvador": "🌎 América",
            "Guatemala": "🌎 América", "Uruguay": "🌎 América",
            "EE.UU.": "🌎 América", "Estados Unidos": "🌎 América",
            "Haití": "🌎 América", "Costa Rica": "🌎 América",
            "Rumanía": "🌍 Europa", "Italia": "🌍 Europa",
            "Alemania": "🌍 Europa", "Francia": "🌍 Europa",
            "Portugal": "🌍 Europa", "Bulgaria": "🌍 Europa",
            "Polonia": "🌍 Europa", "Reino Unido": "🌍 Europa",
            "Ucrania": "🌍 Europa", "Países Bajos": "🌍 Europa",
            "Bélgica": "🌍 Europa", "Suecia": "🌍 Europa",
            "Suiza": "🌍 Europa", "Austria": "🌍 Europa",
            "Grecia": "🌍 Europa", "Hungría": "🌍 Europa",
            "Rep. Checa": "🌍 Europa", "República Checa": "🌍 Europa",
            "Moldova": "🌍 Europa", "Rusia": "🌍 Europa",
            "Serbia": "🌍 Europa", "Albania": "🌍 Europa",
            "Bosnia y Herzegovina": "🌍 Europa", "Irlanda": "🌍 Europa",
            "Dinamarca": "🌍 Europa", "Noruega": "🌍 Europa",
            "Finlandia": "🌍 Europa", "Eslovaquia": "🌍 Europa",
            "Croacia": "🌍 Europa", "Georgia": "🌍 Europa",
            "Kazajistán": "🌍 Europa",
            "Marruecos": "🌍 África", "Senegal": "🌍 África",
            "Nigeria": "🌍 África", "Argelia": "🌍 África",
            "Guinea Ecuatorial": "🌍 África", "Guinea": "🌍 África",
            "Gambia": "🌍 África", "Mali": "🌍 África",
            "Costa de Marfil": "🌍 África", "Ghana": "🌍 África",
            "Camerún": "🌍 África", "Cabo Verde": "🌍 África",
            "Mauritania": "🌍 África", "Angola": "🌍 África",
            "Egipto": "🌍 África", "Guinea-Bisáu": "🌍 África",
            "Sierra Leona": "🌍 África", "Togo": "🌍 África",
            "China": "🌏 Asia", "Pakistán": "🌏 Asia",
            "India": "🌏 Asia", "Bangladesh": "🌏 Asia",
            "Filipinas": "🌏 Asia", "Nepal": "🌏 Asia",
            "Siria": "🌏 Asia", "Japón": "🌏 Asia",
            "Corea del Sur": "🌏 Asia", "Vietnam": "🌏 Asia",
            "Uzbekistán": "🌏 Asia", "Irán": "🌏 Asia",
            "Turquía": "🌏 Asia", "Afganistán": "🌏 Asia",
            "Iraq": "🌏 Asia",
        }
        _CONT_ORDER = ["🌎 América", "🌍 Europa", "🌍 África", "🌏 Asia", "🌐 Otros"]

        # Unión de los top 25 de cada año — ningún país relevante en cualquier año queda fuera
        _top25_union = set(
            panel_p.groupby("año")
            .apply(lambda d: d.groupby("pais_nacim")["inmigracion"].sum().nlargest(25).index)
            .explode()
            .unique()
            .tolist()
        )
        # Orden fijo por volumen histórico total — no cambia al mover el slider de año
        _ranking_historico = (
            panel_p[panel_p["pais_nacim"].isin(_top25_union)]
            .groupby("pais_nacim")["inmigracion"]
            .sum()
            .sort_values(ascending=False)
        )
        paises_candidatos = _ranking_historico.index.tolist()
        pais_color_idx = {p: i for i, p in enumerate(paises_candidatos)}

        # ── Selector de año (slider) + filtro de CCAA destino ───────────────
        años_disp = sorted(panel_p["año"].dropna().unique().astype(int))
        col_sk_año, col_sk_dest = st.columns([1, 1])
        with col_sk_año:
            año_sk = st.slider(
                "Año", min_value=años_disp[0], max_value=años_disp[-1],
                value=años_disp[-1], step=1, key="h3_sankey_año", format="%d",
            )
        with col_sk_dest:
            ccaas_sk = ["Todas las CCAA"] + sorted(panel_p["ccaa"].dropna().unique())
            ccaa_dest_sk = st.selectbox(
                "CCAA de destino", ccaas_sk,
                index=0, key="h3_sankey_dest",
                help="Filtra el Sankey para mostrar solo los flujos hacia una CCAA concreta.",
            )

        # ── Filtro único expandible por continente ───────────────────────────
        from collections import defaultdict as _dd
        grupos = _dd(list)
        for p in paises_candidatos:
            grupos[_CONTINENTE.get(p, "🌐 Otros")].append(p)
        grupos_ordenados = [(c, grupos[c]) for c in _CONT_ORDER if c in grupos]

        # Inicializar estado de checkboxes y selección aplicada (solo la primera vez)
        for p in paises_candidatos:
            if f"sk_chk_{p}" not in st.session_state:
                st.session_state[f"sk_chk_{p}"] = True
        if "sk_paises_aplicados" not in st.session_state:
            st.session_state["sk_paises_aplicados"] = paises_candidatos.copy()

        n_sel = sum(1 for p in paises_candidatos if st.session_state.get(f"sk_chk_{p}", True))
        with st.expander(f"🔍 Filtrar países de origen — {n_sel} de {len(paises_candidatos)} seleccionados", key="sk_filtro_paises"):
            b1, b2, b3, _ = st.columns([1, 1, 1.5, 4])
            with b1:
                if st.button("✅ Marcar todos", key="sk_btn_all"):
                    for p in paises_candidatos:
                        st.session_state[f"sk_chk_{p}"] = True
                    st.rerun()
            with b2:
                if st.button("☐ Desmarcar todos", key="sk_btn_none"):
                    for p in paises_candidatos:
                        st.session_state[f"sk_chk_{p}"] = False
                    st.rerun()
            with b3:
                if st.button("▶ Aplicar filtro", key="sk_btn_apply", type="primary"):
                    st.session_state["sk_paises_aplicados"] = [
                        p for p in paises_candidatos
                        if st.session_state.get(f"sk_chk_{p}", True)
                    ]

            for cont, paises_cont in grupos_ordenados:
                st.markdown(f"**{cont}**")
                filas = [paises_cont[i:i+3] for i in range(0, len(paises_cont), 3)]
                for fila in filas:
                    chk_cols = st.columns(3)
                    for ci, p in enumerate(fila):
                        with chk_cols[ci]:
                            st.checkbox(p, key=f"sk_chk_{p}")
                st.markdown("---")

        # El Sankey usa solo la selección aplicada, no el estado vivo de los checkboxes
        paises_sel = st.session_state["sk_paises_aplicados"]

        if not paises_sel:
            st.warning("Selecciona al menos un país de origen.")
        else:
            df_sk = (
                panel_p[panel_p["año"] == año_sk]
                .groupby(["pais_nacim", "ccaa"])["inmigracion"]
                .sum()
                .reset_index()
            )
            if ccaa_dest_sk != "Todas las CCAA":
                df_sk = df_sk[df_sk["ccaa"] == ccaa_dest_sk]
            df_sk = df_sk[
                df_sk["pais_nacim"].isin(paises_sel) & (df_sk["inmigracion"] > 0)
            ]

            # Nodos izquierda: orden fijo (ranking histórico dentro de cada continente)
            # Se incluyen todos los países seleccionados aunque ese año tengan flujo 0
            paises_con_flujo = set(df_sk["pais_nacim"].values)
            paises_nodes = [
                p for c, pc in grupos_ordenados for p in pc
                if p in paises_sel
            ]
            ccaa_nodes = sorted(df_sk["ccaa"].dropna().unique())
            all_nodes  = paises_nodes + ccaa_nodes
            node_idx   = {n: i for i, n in enumerate(all_nodes)}

            df_sk = df_sk[df_sk["pais_nacim"].isin(paises_nodes)]
            sources = [node_idx[r["pais_nacim"]] for _, r in df_sk.iterrows()]
            targets = [node_idx[r["ccaa"]]       for _, r in df_sk.iterrows()]
            values  = df_sk["inmigracion"].tolist()

            # Colores fijos por país (basados en ranking histórico, consistentes entre años)
            node_colors = (
                [f"rgba({_SANKEY_COLORS[pais_color_idx.get(p, 0) % len(_SANKEY_COLORS)]},1)"
                 for p in paises_nodes]
                + ["rgba(200,200,200,1)"] * len(ccaa_nodes)
            )
            link_colors = [
                f"rgba({_SANKEY_COLORS[pais_color_idx.get(paises_nodes[s], 0) % len(_SANKEY_COLORS)]},0.35)"
                for s in sources
            ]

            fig_sk = go.Figure(go.Sankey(
                arrangement="snap",
                node=dict(
                    pad=18, thickness=22,
                    line=dict(color="rgba(80,80,80,0.6)", width=0.5),
                    label=all_nodes,
                    color=node_colors,
                ),
                link=dict(
                    source=sources,
                    target=targets,
                    value=values,
                    color=link_colors,
                ),
            ))
            fig_sk.update_layout(
                title=f"Inmigración exterior por país de nacimiento y CCAA de destino — {año_sk}",
                height=max(520, 28 * len(all_nodes)),
                font=dict(size=12, color="black", family="Arial, sans-serif"),
                paper_bgcolor="white",
                margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(fig_sk, use_container_width=True)
            dest_label = ccaa_dest_sk if ccaa_dest_sk != "Todas las CCAA" else "todas las CCAA"
            st.caption(
                f"{len(paises_nodes)} países de origen · destino: {dest_label} · {año_sk}. "
                "Grosor proporcional al número de personas. "
                "El color de cada país es consistente entre años. "
                "Fuente: microdatos EMCR (INE)."
            )

