"""
Carga de datos compartida entre páginas de la app Streamlit.
Usa @st.cache_data para que el panel se compute/lea solo una vez por sesión.
"""
import pandas as pd
import numpy as np
import streamlit as st

from src.config import TABLES, MICRODATOS_DIR, PANEL_PAIS_CCAA
from src.etl.panel_builder import build_panel_ccaa, add_log_transforms
from src.etl.loaders import load_emcr_inmigracion_pais_ccaa
from src.analysis.clustering import (
    prepare_features, fit_kmeans, pca_2d, FEATURE_COLS,
)


@st.cache_data(show_spinner="Cargando datos del INE…")
def get_panel() -> pd.DataFrame:
    """
    Lee el panel desde parquet si existe; si no, lo construye desde los CSV
    originales y lo guarda para futuras sesiones.
    """
    parquet = TABLES / "panel_ccaa.parquet"
    if parquet.exists():
        return pd.read_parquet(parquet)

    TABLES.mkdir(parents=True, exist_ok=True)
    panel = build_panel_ccaa()
    panel = add_log_transforms(panel)
    panel.to_parquet(parquet, index=False)
    panel.to_csv(
        TABLES / "panel_ccaa.csv",
        index=False, sep=";", encoding="utf-8-sig",
    )
    return panel


@st.cache_data(show_spinner="Calculando clusters…")
def get_panel_clusters(k: int = 4) -> tuple[pd.DataFrame, object, np.ndarray, list]:
    """
    Devuelve (panel_con_cluster, modelo_kmeans, coords_pca_2d, nombres_ccaa).
    Se recalcula si cambia k.
    """
    panel = get_panel()
    df_scaled, _, df_orig = prepare_features(panel, year=None)
    X = df_scaled[FEATURE_COLS].values
    km = fit_kmeans(X, n_clusters=k)
    df_orig = df_orig.copy()
    df_orig["cluster"] = km.labels_
    coords, _ = pca_2d(X)
    ccaa_names = df_scaled["ccaa"].tolist()

    cluster_map = df_orig[["ccaa", "cluster"]].copy()
    panel_c = panel.merge(cluster_map, on="ccaa", how="left")
    return panel_c, km, coords, ccaa_names


@st.cache_data(show_spinner="Procesando microdatos EMCR por nacionalidad… (solo la primera vez)")
def get_panel_pais_ccaa() -> pd.DataFrame:
    """
    Panel CCAA × año × país de nacimiento (inmigraciones exteriores 2021-2024).
    Se construye desde los ZIPs de microdatos EMCR la primera vez y se guarda en parquet.
    """
    if PANEL_PAIS_CCAA.exists():
        return pd.read_parquet(PANEL_PAIS_CCAA)

    TABLES.mkdir(parents=True, exist_ok=True)
    panel = load_emcr_inmigracion_pais_ccaa(MICRODATOS_DIR)
    panel.to_parquet(PANEL_PAIS_CCAA, index=False)
    return panel


@st.cache_data(show_spinner=False)
def get_panel_inm_bruta() -> pd.DataFrame:
    """
    Inmigración bruta exterior por CCAA y año (2021-2024), agregada desde
    los microdatos EMCR. Usada como variable dependiente en H2 principal.
    """
    panel_p = get_panel_pais_ccaa()
    return (
        panel_p.groupby(["ccaa", "año"])["inmigracion"]
        .sum()
        .reset_index()
        .rename(columns={"inmigracion": "inm_bruta"})
    )


def kpis_nacionales(panel: pd.DataFrame, año: int = None) -> dict:
    """Devuelve métricas nacionales para el año indicado (o el más reciente).
    Usa min_count=1 para que sum() devuelva NaN cuando todos los valores son NaN,
    en lugar de 0 (que ocurre cuando los datos aún no están disponibles para ese año).
    """
    if año is None:
        año = int(panel["año"].max())
    df = panel[panel["año"] == año]
    return {
        "año": año,
        "viajeros_hotel_M":  df["viajeros_hotel"].sum(min_count=1) / 1e6,
        "viajeros_apart_M":  df["viajeros_apart"].sum(min_count=1) / 1e6,
        "flujo_inmi_ext_k":  df["flujo_inmigracion_ext"].sum(min_count=1) / 1e3,
        "ipv_medio":         df["ipv"].mean(),
        "viviendas_tur":     df["viviendas_turisticas"].sum(min_count=1),
    }
