"""
Clustering geográfico de CCAA según el patrón canónico (H2).

El patrón canónico: turismo + inmigración + precio vivienda crecen juntos.
El clustering identifica tipologías de territorio y sus desviaciones.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA


FEATURE_COLS = [
    "viajeros_total",
    "viviendas_turisticas",
    "saldo_migratorio_ext",
    "saldo_migratorio_int",
    "ipv",
]

CLUSTER_LABELS = {
    0: "Por definir",
    1: "Por definir",
    2: "Por definir",
    3: "Por definir",
}


def prepare_features(panel: pd.DataFrame, year: int = None) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Extrae y estandariza las features de clustering.
    Si year es None, usa la media del período completo por CCAA.
    Devuelve (df_scaled, scaler).
    """
    if year is not None:
        df = panel[panel["año"] == year].copy()
    else:
        df = panel.groupby("ccaa")[FEATURE_COLS].mean().reset_index()

    df = df.dropna(subset=FEATURE_COLS)
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURE_COLS])
    df_scaled = pd.DataFrame(X, columns=FEATURE_COLS, index=df.index)
    df_scaled["ccaa"] = df["ccaa"].values
    return df_scaled, scaler, df


def silhouette_analysis(X: np.ndarray, k_range=range(2, 8)) -> dict:
    """Devuelve scores de silhouette para cada k para elegir el número óptimo."""
    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        scores[k] = silhouette_score(X, labels)
    return scores


def elbow_inertia(X: np.ndarray, k_range=range(1, 9)) -> dict:
    """Inercia (WCSS) para el método del codo."""
    inertias = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias[k] = km.inertia_
    return inertias


def fit_kmeans(X: np.ndarray, n_clusters: int = 4) -> KMeans:
    """Ajusta K-means con semilla fija."""
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    km.fit(X)
    return km


def fit_hierarchical(X: np.ndarray, n_clusters: int = 4, linkage: str = "ward") -> AgglomerativeClustering:
    """Clustering jerárquico (ward por defecto)."""
    hc = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    hc.fit(X)
    return hc


def pca_2d(X: np.ndarray) -> tuple[np.ndarray, PCA]:
    """Reduce a 2 componentes principales para visualización."""
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    return coords, pca


def describe_clusters(panel_with_clusters: pd.DataFrame, feature_cols=FEATURE_COLS) -> pd.DataFrame:
    """Medias de cada variable por cluster (sin estandarizar) para interpretación."""
    return (
        panel_with_clusters
        .groupby("cluster")[feature_cols]
        .mean()
        .round(2)
    )


def plot_elbow_silhouette(panel: pd.DataFrame, save_path=None):
    """Genera figura combinada de codo + silhouette para selección de k."""
    df_scaled, _, _ = prepare_features(panel)
    X = df_scaled[FEATURE_COLS].values

    inertias = elbow_inertia(X)
    scores = silhouette_analysis(X)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(list(inertias.keys()), list(inertias.values()), "o-", color="steelblue")
    axes[0].set_xlabel("Número de clusters (k)")
    axes[0].set_ylabel("Inercia (WCSS)")
    axes[0].set_title("Método del codo")

    axes[1].plot(list(scores.keys()), list(scores.values()), "o-", color="darkorange")
    axes[1].set_xlabel("Número de clusters (k)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].set_title("Análisis de silhouette")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
