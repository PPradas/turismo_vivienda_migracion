"""
Construcción del panel longitudinal (CCAA × año).

Integra las tres dimensiones del TFM:
  - Turismo   : viajeros hoteleros + viajeros en apartamentos + viviendas turísticas
  - Migración : saldo migratorio exterior combinando dos series:
      · 2016-2020: Estadística de Migraciones (EM) — serie semestral provincial
                   (SALDO_EXT_PROV_SEM, disponible 2008-2022S1), agregada a CCAA
                   sumando los dos semestres de cada año. NOTA: el nombre correcto
                   es "EM – Estadística de Migraciones", no "EVR".
      · 2021-2024: serie EMCR anual por CCAA (SALDOS_CCAA).
      El corte entre ambas series se fija en el primer año disponible en EMCR
      (años_emcr). En la práctica, la EM semestral cubre hasta 2022S1, pero como
      EMCR arranca en 2021, la serie semestral queda restringida a 2016-2020.
  - Vivienda  : IPV por CCAA

Nota sobre el saldo interior:
  La serie semestral SALDO_INT_CCAA_SEM llega hasta 2022S1 (dos semestres completos
  hasta 2021), por lo que la cobertura pre-EMCR del saldo interior es 2016-2021.
  El código usa el mismo corte que para el exterior (años_emcr = 2021-2024), de modo
  que para 2021 el interior proviene de la EMCR (tiene prioridad).
"""
import numpy as np
import pandas as pd

from src.config import (
    HOTELES_VIAJEROS,
    APART_VIAJEROS_CCAA,
    VIV_TURISTICAS_PROV,
    SALDOS_CCAA,
    SALDO_EXT_PROV_SEM,
    SALDO_INT_CCAA_SEM,
    IPV_CCAA,
    YEAR_START,
    YEAR_END,
    COVID_YEARS,
)
from src.etl.loaders import (
    load_hoteles_viajeros,
    load_apartamentos_viajeros_ccaa,
    load_viviendas_turisticas,
    load_saldos_migratorios,
    load_saldo_ext_prov_semestral,
    load_saldo_int_ccaa_semestral,
    load_ipv_ccaa,
    _strip_code,
)


# Mapeo provincia (nombre tras _strip_code) → CCAA (nombre exacto del panel)
PROV_TO_CCAA = {
    "Araba/Álava":              "País Vasco",
    "Albacete":                 "Castilla - La Mancha",
    "Alicante/Alacant":         "Comunitat Valenciana",
    "Almería":                  "Andalucía",
    "Ávila":                    "Castilla y León",
    "Badajoz":                  "Extremadura",
    "Balears, Illes":           "Balears, Illes",
    "Barcelona":                "Cataluña",
    "Burgos":                   "Castilla y León",
    "Cáceres":                  "Extremadura",
    "Cádiz":                    "Andalucía",
    "Castellón/Castelló":       "Comunitat Valenciana",
    "Ciudad Real":              "Castilla - La Mancha",
    "Córdoba":                  "Andalucía",
    "Coruña, A":                "Galicia",
    "Cuenca":                   "Castilla - La Mancha",
    "Girona":                   "Cataluña",
    "Granada":                  "Andalucía",
    "Guadalajara":              "Castilla - La Mancha",
    "Gipuzkoa":                 "País Vasco",
    "Huelva":                   "Andalucía",
    "Huesca":                   "Aragón",
    "Jaén":                     "Andalucía",
    "León":                     "Castilla y León",
    "Lleida":                   "Cataluña",
    "Rioja, La":                "Rioja, La",
    "Lugo":                     "Galicia",
    "Madrid":                   "Madrid, Comunidad de",
    "Málaga":                   "Andalucía",
    "Murcia":                   "Murcia, Región de",
    "Navarra":                  "Navarra, Comunidad Foral de",
    "Ourense":                  "Galicia",
    "Asturias":                 "Asturias, Principado de",
    "Palencia":                 "Castilla y León",
    "Palmas, Las":              "Canarias",
    "Pontevedra":               "Galicia",
    "Salamanca":                "Castilla y León",
    "Santa Cruz de Tenerife":   "Canarias",
    "Cantabria":                "Cantabria",
    "Segovia":                  "Castilla y León",
    "Sevilla":                  "Andalucía",
    "Soria":                    "Castilla y León",
    "Tarragona":                "Cataluña",
    "Teruel":                   "Aragón",
    "Toledo":                   "Castilla - La Mancha",
    "Valencia/València":        "Comunitat Valenciana",
    "Valladolid":               "Castilla y León",
    "Bizkaia":                  "País Vasco",
    "Zamora":                   "Castilla y León",
    "Zaragoza":                 "Aragón",
    "Ceuta":                    "Ceuta",
    "Melilla":                  "Melilla",
}


def _agg_turismo_anual(path) -> pd.DataFrame:
    """Agrega viajeros y pernoctaciones hoteleras a nivel CCAA-año."""
    df = load_hoteles_viajeros(path)
    df = df[df["ccaa"].notna() & (df["ccaa"] != "")].copy()

    viajeros = (
        df[df["indicador"] == "Viajero"]
        .groupby(["ccaa", "año"])["valor"]
        .sum(min_count=1)
        .reset_index()
        .rename(columns={"valor": "viajeros_hotel"})
    )
    pernoc = (
        df[df["indicador"] == "Pernoctaciones"]
        .groupby(["ccaa", "año"])["valor"]
        .sum(min_count=1)
        .reset_index()
        .rename(columns={"valor": "pernoctaciones_hotel"})
    )
    return viajeros.merge(pernoc, on=["ccaa", "año"], how="outer")


def _agg_apartamentos_anual(path) -> pd.DataFrame:
    """Agrega viajeros y pernoctaciones en apartamentos turísticos a nivel CCAA-año."""
    df = load_apartamentos_viajeros_ccaa(path)
    df = df[df["ccaa"].notna() & (df["ccaa"] != "")].copy()

    viajeros = (
        df[df["indicador"] == "Viajero"]
        .groupby(["ccaa", "año"])["valor"]
        .sum(min_count=1)
        .reset_index()
        .rename(columns={"valor": "viajeros_apart"})
    )
    pernoc = (
        df[df["indicador"] == "Pernoctaciones"]
        .groupby(["ccaa", "año"])["valor"]
        .sum(min_count=1)
        .reset_index()
        .rename(columns={"valor": "pernoctaciones_apart"})
    )
    return viajeros.merge(pernoc, on=["ccaa", "año"], how="outer")


def _agg_viv_turisticas_anual(path) -> pd.DataFrame:
    """Media anual de viviendas turísticas y plazas por CCAA."""
    df = load_viviendas_turisticas(path)
    df = df[df["ccaa"].notna() & (df["ccaa"] != "")].copy()

    vt = (
        df[df["indicador"] == "Viviendas turísticas"]
        .groupby(["ccaa", "año"])["valor"]
        .mean()
        .reset_index()
        .rename(columns={"valor": "viviendas_turisticas"})
    )
    plazas = (
        df[df["indicador"] == "Plazas"]
        .groupby(["ccaa", "año"])["valor"]
        .mean()
        .reset_index()
        .rename(columns={"valor": "plazas_turisticas"})
    )
    return vt.merge(plazas, on=["ccaa", "año"], how="outer")


def _agg_saldo_ext_prov_a_ccaa(path) -> pd.DataFrame:
    """
    Convierte la serie semestral provincial (2008-2022S1) a saldo anual por CCAA.
    Solo incluye años con los dos semestres completos.
    Resultado: ccaa, año, saldo_migratorio_ext, flujo_inmigracion_ext
    """
    df = load_saldo_ext_prov_semestral(path)
    df["ccaa"] = df["provincia"].apply(_strip_code).map(PROV_TO_CCAA)
    df = df[df["ccaa"].notna()].copy()

    # Descartar años sin los dos semestres (ej. 2022 solo tiene S1)
    sem_count = df.groupby(["ccaa", "año"])["semestre"].nunique()
    full_years = sem_count[sem_count == 2].reset_index()[["ccaa", "año"]]
    df = df.merge(full_years, on=["ccaa", "año"])

    anual = (
        df.groupby(["ccaa", "año"])["valor"]
        .sum(min_count=2)
        .reset_index()
        .rename(columns={"valor": "saldo_migratorio_ext"})
    )
    anual["flujo_inmigracion_ext"] = anual["saldo_migratorio_ext"]
    return anual


def _agg_saldo_int_semestral_a_ccaa(path) -> pd.DataFrame:
    """
    Convierte la serie semestral de saldo interior por CCAA (2008-2022S1) a saldo anual.
    Solo incluye años con los dos semestres completos (hasta 2021).
    Resultado: ccaa, año, saldo_migratorio_int
    """
    df = load_saldo_int_ccaa_semestral(path)
    df = df[df["ccaa"].notna()].copy()

    sem_count = df.groupby(["ccaa", "año"])["semestre"].nunique()
    full_years = sem_count[sem_count == 2].reset_index()[["ccaa", "año"]]
    df = df.merge(full_years, on=["ccaa", "año"])

    return (
        df.groupby(["ccaa", "año"])["valor"]
        .sum(min_count=2)
        .reset_index()
        .rename(columns={"valor": "saldo_migratorio_int"})
    )


def _agg_migracion_anual(saldos_path, saldo_prov_path, saldo_int_path) -> pd.DataFrame:
    """
    Combina series de saldo migratorio exterior e interior.

    Exterior:
      - 2016-2020: serie semestral provincial agregada a CCAA.
      - 2021-2024: serie EMCR anual por CCAA (tiene prioridad).
    Interior:
      - 2016-2021: serie semestral por CCAA (hasta 2022S1 → años completos hasta 2021).
      - 2022-2024: serie EMCR anual por CCAA.

    Columnas producidas:
      - saldo_migratorio_ext  : saldo neto con el extranjero (puede ser negativo)
      - flujo_inmigracion_ext : alias de saldo_migratorio_ext
      - saldo_migratorio_int  : saldo interautonómico (entradas - salidas entre CCAA)
    """
    saldos = load_saldos_migratorios(saldos_path)
    años_emcr = saldos["año"].dropna().unique()

    # EMCR: saldo exterior
    emcr_ext = (
        saldos[saldos["tipo_saldo"] == "Saldo exterior"]
        .groupby(["territorio", "año"])["valor"]
        .sum(min_count=1)
        .reset_index()
        .rename(columns={"territorio": "ccaa", "valor": "saldo_migratorio_ext"})
    )
    emcr_ext["flujo_inmigracion_ext"] = emcr_ext["saldo_migratorio_ext"]

    # EMCR: saldo interior
    emcr_int = (
        saldos[saldos["tipo_saldo"] == "Saldo interior"]
        .groupby(["territorio", "año"])["valor"]
        .sum(min_count=1)
        .reset_index()
        .rename(columns={"territorio": "ccaa", "valor": "saldo_migratorio_int"})
    )

    emcr = emcr_ext.merge(emcr_int, on=["ccaa", "año"], how="outer")

    # Serie semestral exterior → solo años no cubiertos por EMCR
    prov_ext = _agg_saldo_ext_prov_a_ccaa(saldo_prov_path)
    prov_ext = prov_ext[~prov_ext["año"].isin(años_emcr)].copy()

    # Serie semestral interior → solo años no cubiertos por EMCR
    ccaa_int = _agg_saldo_int_semestral_a_ccaa(saldo_int_path)
    ccaa_int = ccaa_int[~ccaa_int["año"].isin(años_emcr)].copy()

    # Combinar pre-EMCR: exterior + interior por CCAA/año
    pre_emcr = prov_ext.merge(ccaa_int, on=["ccaa", "año"], how="outer")

    return pd.concat([pre_emcr, emcr], ignore_index=True)


def build_panel_ccaa(
    year_start: int = YEAR_START,
    year_end: int = YEAR_END,
) -> pd.DataFrame:
    """
    Construye el panel longitudinal CCAA × año con las tres dimensiones.
    Rango temporal: 2016-2024, migración exterior completa para todo el período.
    """
    turismo      = _agg_turismo_anual(HOTELES_VIAJEROS)
    apartamentos = _agg_apartamentos_anual(APART_VIAJEROS_CCAA)
    viv_tur      = _agg_viv_turisticas_anual(VIV_TURISTICAS_PROV)
    migracion    = _agg_migracion_anual(SALDOS_CCAA, SALDO_EXT_PROV_SEM, SALDO_INT_CCAA_SEM)
    vivienda     = load_ipv_ccaa(IPV_CCAA)

    panel = (
        turismo
        .merge(apartamentos, on=["ccaa", "año"], how="outer")
        .merge(viv_tur,      on=["ccaa", "año"], how="outer")
        .merge(migracion,    on=["ccaa", "año"], how="outer")
        .merge(vivienda,     on=["ccaa", "año"], how="outer")
    )

    panel = panel[
        (panel["año"] >= year_start) & (panel["año"] <= year_end) &
        panel["ccaa"].notna() & (panel["ccaa"] != "")
    ].copy()

    # Viajeros totales: hotel + apartamentos (NaN solo si ambos son NaN)
    panel["viajeros_total"] = (
        panel["viajeros_hotel"].fillna(0) + panel["viajeros_apart"].fillna(0)
    ).where(panel["viajeros_hotel"].notna() | panel["viajeros_apart"].notna())

    panel["covid"] = panel["año"].isin(COVID_YEARS).astype(int)
    # Dummy de cambio de fuente migratoria: 0 = serie semestral provincial (hasta 2020),
    # 1 = EMCR anual (desde 2021). Controla el salto de nivel entre ambas metodologías.
    panel["post_emcr"] = (panel["año"] >= 2021).astype(int)
    panel = panel.sort_values(["ccaa", "año"]).reset_index(drop=True)
    return panel


def add_log_transforms(panel: pd.DataFrame) -> pd.DataFrame:
    """Añade columnas log1p para variables de flujo (asimétricas)."""
    cols_log = [
        "viajeros_hotel", "pernoctaciones_hotel",
        "viajeros_apart", "pernoctaciones_apart",
        "viajeros_total",
        "viviendas_turisticas", "plazas_turisticas",
    ]
    for col in cols_log:
        if col in panel.columns:
            panel[f"log_{col}"] = np.log1p(panel[col])

    # flujo_inmigracion_ext es un saldo neto; aplicamos log1p sobre la parte positiva
    if "flujo_inmigracion_ext" in panel.columns:
        panel["log_flujo_inmigracion_ext"] = np.log1p(
            panel["flujo_inmigracion_ext"].clip(lower=0)
        )

    if "saldo_migratorio_ext" in panel.columns:
        panel["log_saldo_abs"] = np.log1p(panel["saldo_migratorio_ext"].abs())

    return panel


def add_per_capita(panel: pd.DataFrame, pop_path=None) -> pd.DataFrame:
    """Normaliza flujos por población (placeholder hasta incorporar Padrón)."""
    if pop_path is None:
        return panel
    pop = pd.read_csv(pop_path, sep=";", encoding="utf-8-sig", dtype=str)
    # TODO: merge y división por población
    return panel
