# -*- coding: utf-8 -*-
"""
Módulo de clustering RFM para análisis de clientes.
Compatible con ejecución local y SonarQube.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import os


def load_rfm_data(filename: str):
    """Carga archivo Excel RFM y devuelve un DataFrame."""
    if not os.path.exists(filename):
        raise FileNotFoundError(f"❌ No se encontró el archivo: {filename}")

    df = pd.read_excel(filename)
    required_cols = {"Recency", "Frequency", "Monetary"}

    if not required_cols.issubset(df.columns):
        raise ValueError(f"❌ El archivo debe contener columnas: {required_cols}")

    return df


def compute_clustering(df: pd.DataFrame, k: int = 4):
    """Ejecuta clustering KMeans sobre DF con columnas RFM."""

    X = df[['Recency', 'Frequency', 'Monetary']].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=50)
    df["cluster"] = kmeans.fit_predict(X_scaled)

    return df, kmeans


def assign_segments(df: pd.DataFrame):
    """Asigna segmentación por tipo de cliente."""

    mapping = {
        0: 'Clientes de alto valor',
        1: 'Clientes de bajo valor',
        2: 'Clientes esporádicos con compras altas',
        3: 'Clientes frecuentes con montos bajos'
    }

    df["segmento"] = df["cluster"].map(mapping)
    return df


def export_results(df: pd.DataFrame, filename="RFM_Clusters_Segmentados.xlsx"):
    """Exporta el archivo con los clusters."""
    df.to_excel(filename, index=False)
    return filename


if __name__ == "__main__":
    print("🚀 Ejecutando clustering...")

    df = load_rfm_data("RFM_Resultados.xlsx")
    df, model = compute_clustering(df, k=4)
    df = assign_segments(df)

    output = export_results(df)

    print("✅ Archivo generado:", output)
