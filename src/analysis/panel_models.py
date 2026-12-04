"""
Modelos de panel de datos para contraste de hipótesis H1, H2, H3.

Requiere: linearmodels >= 5.3
  pip install linearmodels

H1 – especificación principal:
    ipv ~ log_viviendas_turisticas + covid + FE(CCAA)
H1 – robustez: ídem + saldo migratorio como control de variable omitida
H1 – robustez TWFE: ídem con efectos fijos de entidad y año

H2 – especificación principal (flujos brutos, 2021-2024):
    log(inm_bruta) ~ log(viajeros_total) + FE(CCAA)
H2 – robustez TWFE: ídem con efectos fijos de entidad y año
H2 – robustez (tasas de variación, 2016-2024):
    Δlog(saldo_neto) ~ Δlog(viajeros_total) + break_emcr + covid_drop + FE(CCAA)
    break_emcr: dummy puntual en 2021 (salto metodológico, NO persistente)
    covid_drop: dummy puntual en 2020 (caída turística COVID)

H3a: inercia migratoria territorial
    log(saldo_ext)_t ~ lag1 + post_emcr + FE(CCAA)
    Sesgo Nickell: −(1+β)/(T−1) ≈ −0.18 con T=8, β=0.26

H3b: efecto llamada por origen
    Panel completado con 0s antes de calcular retardos (evita skip de años sin flujo)
    β ≈ 0.98 mide persistencia/inercia
"""
import warnings
import numpy as np
import pandas as pd

try:
    from linearmodels.panel import PanelOLS, PooledOLS, BetweenOLS
    from linearmodels.panel import compare
    HAS_LINEARMODELS = True
except ImportError:
    HAS_LINEARMODELS = False
    warnings.warn("linearmodels no está instalado. Instala con: pip install linearmodels")

import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_white


def prepare_panel_index(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte el panel a MultiIndex (ccaa, año) requerido por linearmodels.
    Elimina CCAA con < 3 años de datos para evitar singletons.
    """
    df = panel.copy()
    df["año"] = df["año"].astype(int)
    df = df.set_index(["ccaa", "año"])

    counts = df.groupby(level="ccaa").size()
    valid_ccaa = counts[counts >= 3].index
    df = df.loc[valid_ccaa]
    return df


def add_lags(panel: pd.DataFrame, col: str, lags: int = 1) -> pd.DataFrame:
    """Añade columnas de retardos temporales dentro de cada CCAA."""
    df = panel.copy().sort_values(["ccaa", "año"])
    for lag in range(1, lags + 1):
        df[f"lag{lag}_{col}"] = df.groupby("ccaa")[col].shift(lag)
    return df


# ── H1 ────────────────────────────────────────────────────────────────────────

def run_h1(panel: pd.DataFrame) -> object:
    """
    H1: concentración turística eleva precios de vivienda.
    ipv ~ log_viviendas_turisticas + covid + FE(CCAA)

    Solo entity_effects (no time_effects) porque la EVT solo tiene datos desde 2020.
    Con TWFE, los efectos año absorberían la variación temporal disponible (T=5).
    Se controla el COVID explícitamente como variable dummy.
    Ver robustez en run_h1_robustez (control inmigración) y run_h1_twfe (TWFE).
    """
    df = panel.dropna(subset=["ipv", "log_viviendas_turisticas"]).copy()
    df = prepare_panel_index(df)

    if not HAS_LINEARMODELS:
        return _ols_fallback(df, dep="ipv", exog=["log_viviendas_turisticas", "covid"])

    exog = df[["log_viviendas_turisticas", "covid"]]
    mod = PanelOLS(df["ipv"], exog, entity_effects=True, time_effects=False)
    return mod.fit(cov_type="clustered", cluster_entity=True)


def run_h1_robustez(panel: pd.DataFrame) -> object:
    """
    H1 robustez: añade el saldo migratorio exterior como control.

    Verifica que β(log_viviendas_turisticas) no esté recogiendo el efecto de la
    presión demográfica migratoria sobre los precios. Si β permanece significativo
    y similar al principal, la inmigración no es la fuente del sesgo.

    log_flujo_inmigracion_ext = log1p(saldo_migratorio_ext.clip(lower=0)).
    Cuando el saldo es negativo la variable vale 0, lo que infravalora su efecto;
    se usa como proxy de presión migratoria positiva, no como medida simétrica.
    """
    df = panel.dropna(
        subset=["ipv", "log_viviendas_turisticas", "log_flujo_inmigracion_ext"]
    ).copy()
    df = prepare_panel_index(df)

    if not HAS_LINEARMODELS:
        return _ols_fallback(
            df, dep="ipv",
            exog=["log_viviendas_turisticas", "covid", "log_flujo_inmigracion_ext"],
        )

    exog = df[["log_viviendas_turisticas", "covid", "log_flujo_inmigracion_ext"]]
    mod = PanelOLS(df["ipv"], exog, entity_effects=True, time_effects=False)
    return mod.fit(cov_type="clustered", cluster_entity=True)


def run_h1_twfe(panel: pd.DataFrame) -> object:
    """
    H1 robustez TWFE: efectos fijos de entidad y de año.

    La identificación proviene de las diferencias de evolución entre CCAA, no de la
    tendencia común. Con T=5 (2020-2024) los efectos año absorben la tendencia común
    incluyendo el rebote post-COVID. Si β sigue significativo, el resultado es más
    robusto a confusores temporales.
    """
    df = panel.dropna(subset=["ipv", "log_viviendas_turisticas"]).copy()
    df = prepare_panel_index(df)

    if not HAS_LINEARMODELS:
        return _ols_fallback(df, dep="ipv", exog=["log_viviendas_turisticas"])

    exog = df[["log_viviendas_turisticas"]]
    mod = PanelOLS(df["ipv"], exog, entity_effects=True, time_effects=True)
    return mod.fit(cov_type="clustered", cluster_entity=True)


# ── H2 ────────────────────────────────────────────────────────────────────────

def run_h2(panel: pd.DataFrame, panel_pais: pd.DataFrame) -> object:
    """
    H2 – especificación principal: flujos brutos (2021-2024).
    log(inm_bruta) ~ log(viajeros_total) + FE(CCAA)

    Usa inmigraciones brutas (entradas, no saldo neto) para evitar la asimetría
    conceptual de correlacionar un nivel de turismo con una variación migratoria neta.
    FE entidad | errores clusterizados CCAA.
    """
    inm_bruta = (
        panel_pais.groupby(["ccaa", "año"])["inmigracion"]
        .sum()
        .reset_index()
        .rename(columns={"inmigracion": "inm_bruta"})
    )
    df = panel[["ccaa", "año", "log_viajeros_total"]].merge(
        inm_bruta, on=["ccaa", "año"], how="inner"
    )
    df["log_inm_bruta"] = np.log1p(df["inm_bruta"])
    df = df.dropna(subset=["log_inm_bruta", "log_viajeros_total"])
    df = prepare_panel_index(df)

    if not HAS_LINEARMODELS:
        return _ols_fallback(df, dep="log_inm_bruta", exog=["log_viajeros_total"])

    exog = df[["log_viajeros_total"]]
    mod = PanelOLS(df["log_inm_bruta"], exog, entity_effects=True, time_effects=False)
    return mod.fit(cov_type="clustered", cluster_entity=True)


def run_h2_twfe(panel: pd.DataFrame, panel_pais: pd.DataFrame) -> object:
    """
    H2 robustez TWFE: efectos fijos de entidad y de año.

    Con T=4 (2021-2024), los efectos año absorben la recuperación post-COVID común
    a todas las CCAA. La identificación proviene de qué CCAA crecen más en turismo
    que la media en cada año. Si β sigue significativo, la correlación no depende
    solo de la tendencia común de recuperación.
    """
    inm_bruta = (
        panel_pais.groupby(["ccaa", "año"])["inmigracion"]
        .sum()
        .reset_index()
        .rename(columns={"inmigracion": "inm_bruta"})
    )
    df = panel[["ccaa", "año", "log_viajeros_total"]].merge(
        inm_bruta, on=["ccaa", "año"], how="inner"
    )
    df["log_inm_bruta"] = np.log1p(df["inm_bruta"])
    df = df.dropna(subset=["log_inm_bruta", "log_viajeros_total"])
    df = prepare_panel_index(df)

    if not HAS_LINEARMODELS:
        return _ols_fallback(df, dep="log_inm_bruta", exog=["log_viajeros_total"])

    exog = df[["log_viajeros_total"]]
    mod = PanelOLS(df["log_inm_bruta"], exog, entity_effects=True, time_effects=True)
    return mod.fit(cov_type="clustered", cluster_entity=True)


def run_h2_robustez(panel: pd.DataFrame) -> object:
    """
    H2 – robustez: tasas de variación interanual (2016-2024).

    Variable dependiente:   Δlog(saldo_migratorio_ext)
    Variable independiente: Δlog(viajeros_total)

    Controles:
    - break_emcr (año == 2021): dummy puntual para el salto de nivel metodológico
      al pasar de la serie semestral provincial a la EMCR. En primeras diferencias,
      una rotura de nivel solo debe disparar en el año de la rotura (no persistente).
    - covid_drop (año == 2020): controla la caída turística de 2019→2020 (COVID).

    Nota: en 2021 coinciden la rotura metodológica y el rebote COVID; break_emcr
    captura ambos efectos conjuntamente y no pueden separarse con los datos disponibles.

    FE entidad | errores clusterizados CCAA.

    log_flujo_inmigracion_ext = log(saldo_migratorio_ext.clip(0)+1), es decir,
    el saldo neto exterior (no flujo bruto). El nombre refleja la dirección
    conceptual del movimiento, no que sea una medida de entrada bruta.
    """
    df = panel[["ccaa", "año", "log_viajeros_total", "log_flujo_inmigracion_ext"]].copy()
    df = df.sort_values(["ccaa", "año"])
    df["d_log_viaj"] = df.groupby("ccaa")["log_viajeros_total"].diff()
    df["d_log_mig"]  = df.groupby("ccaa")["log_flujo_inmigracion_ext"].diff()
    df["break_emcr"] = (df["año"] == 2021).astype(int)
    df["covid_drop"] = (df["año"] == 2020).astype(int)
    df = df.dropna(subset=["d_log_viaj", "d_log_mig"])
    df = prepare_panel_index(df)

    if not HAS_LINEARMODELS:
        return _ols_fallback(
            df, dep="d_log_mig",
            exog=["d_log_viaj", "break_emcr", "covid_drop"],
        )

    exog = df[["d_log_viaj", "break_emcr", "covid_drop"]]
    mod = PanelOLS(df["d_log_mig"], exog, entity_effects=True, time_effects=False)
    return mod.fit(cov_type="clustered", cluster_entity=True)


# ── H3 ────────────────────────────────────────────────────────────────────────

def run_h3(panel: pd.DataFrame) -> object:
    """
    H3a: inercia migratoria territorial.
    log(saldo_ext)_t ~ lag1_log(saldo_ext)_{t-1} + post_emcr + FE(CCAA)

    Variable: log_flujo_inmigracion_ext = log1p(saldo_migratorio_ext.clip(0))
    FE entidad | errores clusterizados CCAA.

    Sesgo de Nickell [corregido A7]: −(1+β)/(T−1).
    Con T_obs=8 (2017-2024, primer lag pierde 2016) y β≈0.26:
    sesgo ≈ −(1+0.26)/(8−1) ≈ −0.18. β corregido ≈ 0.44.
    La fórmula simple −1/T≈−0.11 es una aproximación para β→0 y subestima el sesgo.
    """
    df = add_lags(panel, "log_flujo_inmigracion_ext", lags=1)
    df = df.dropna(
        subset=["log_flujo_inmigracion_ext", "lag1_log_flujo_inmigracion_ext", "post_emcr"]
    ).copy()
    df = prepare_panel_index(df)

    if not HAS_LINEARMODELS:
        return _ols_fallback(
            df, dep="log_flujo_inmigracion_ext",
            exog=["lag1_log_flujo_inmigracion_ext", "post_emcr"],
        )

    exog = df[["lag1_log_flujo_inmigracion_ext", "post_emcr"]]
    mod = PanelOLS(df["log_flujo_inmigracion_ext"], exog, entity_effects=True, time_effects=False)
    return mod.fit(cov_type="clustered", cluster_entity=True)


def run_h3_origen(panel: pd.DataFrame, panel_pais: pd.DataFrame) -> object:
    """
    H3b – efecto llamada por origen.

    FIX A6a: se completa el panel con todos los pares (ccaa × pais × año) rellenando
    con 0 los años sin flujo registrado, ANTES de calcular el retardo. Con el
    groupby().size() original los pares con 0 llegadas no generaban fila, y
    shift() recogía el valor del año previo con dato (saltando el año en blanco).

    FIX A6b: β ≈ 0.98 indica alta persistencia (AR(1) ≈ 1 → cuasi-paseo aleatorio).
    Mide INERCIA estructural, no efecto red activo: los orígenes grandes siguen siendo
    grandes. Para identificar efecto red genuino se requeriría controlar por choques
    en el país de origen (p. ej. efectos fijos país × año), lo que excede el T=4
    disponible.

    Especificación: log(Inm_{ccaa,pais,t}) ~ α_{ccaa} + β·lag1 + ε
    FE CCAA (dummies) en lugar de FE entidad (ccaa × pais) para evitar el sesgo de
    Nickell severo con T=4: −(1+β)/(T-1) = −(1+0.98)/3 ≈ −0.66.
    """
    df = panel_pais.copy()
    df["año"] = df["año"].astype(int)

    # Completar panel: todas las combinaciones ccaa × pais × año con 0 para las ausentes
    all_ccaa   = df["ccaa"].dropna().unique()
    all_paises = df["pais_nacim"].dropna().unique()
    all_años   = sorted(df["año"].unique())
    full_idx   = pd.MultiIndex.from_product(
        [all_ccaa, all_paises, all_años],
        names=["ccaa", "pais_nacim", "año"],
    )
    df_full = (
        df.set_index(["ccaa", "pais_nacim", "año"])[["inmigracion"]]
        .reindex(full_idx, fill_value=0)
        .reset_index()
    )

    df_full["log_inm"]  = np.log1p(df_full["inmigracion"])
    df_full["entidad"]  = df_full["ccaa"] + " | " + df_full["pais_nacim"]
    df_full = df_full.sort_values(["entidad", "año"])
    df_full["lag1_log_inm"] = df_full.groupby("entidad")["log_inm"].shift(1)
    df_full = df_full.dropna(subset=["log_inm", "lag1_log_inm"])

    # Filtro de volumen: pares ccaa × país con >= 50 inmigraciones totales
    vol       = panel_pais.groupby(["ccaa", "pais_nacim"])["inmigracion"].sum()
    valid_vol = {f"{ccaa} | {pais}" for (ccaa, pais), v in vol.items() if v >= 50}
    df_full   = df_full[df_full["entidad"].isin(valid_vol)]

    ccaa_dummies = pd.get_dummies(df_full["ccaa"], drop_first=True)
    X = sm.add_constant(pd.concat([df_full[["lag1_log_inm"]], ccaa_dummies], axis=1))
    return sm.OLS(df_full["log_inm"], X).fit(
        cov_type="cluster", cov_kwds={"groups": df_full["entidad"]}
    )


# ── Fallback y utilidades ─────────────────────────────────────────────────────

def _ols_fallback(df, dep, exog):
    """MCO pooled como fallback cuando linearmodels no está disponible."""
    df_clean = df.reset_index().dropna(subset=[dep] + exog)
    X = sm.add_constant(df_clean[exog])
    y = df_clean[dep]
    return sm.OLS(y, X).fit(cov_type="HC3")


def compare_models(*results) -> pd.DataFrame:
    """Tabla comparativa de resultados (solo con linearmodels)."""
    if HAS_LINEARMODELS:
        return compare(results)
    rows = []
    for r in results:
        rows.append({
            "params": r.params.to_dict(),
            "r2": getattr(r, "rsquared", None),
        })
    return pd.DataFrame(rows)
