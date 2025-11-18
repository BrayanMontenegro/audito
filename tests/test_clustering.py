import pandas as pd
import pytest
from src.clustering import load_rfm_data, compute_clustering, assign_segments

def test_load_rfm_data_ok():
    df = load_rfm_data("RFM_Resultados.xlsx")
    assert not df.empty
    assert all(col in df.columns for col in ["Recency", "Frequency", "Monetary"])

def test_load_rfm_data_missing():
    with pytest.raises(FileNotFoundError):
        load_rfm_data("archivo_inexistente.xlsx")

def test_compute_clustering():
    df = load_rfm_data("RFM_Resultados.xlsx")
    df_clustered, model = compute_clustering(df, k=4)

    assert "cluster" in df_clustered.columns
    assert df_clustered["cluster"].nunique() == 4

def test_assign_segments():
    df = load_rfm_data("RFM_Resultados.xlsx")
    df, _ = compute_clustering(df, k=4)
    df = assign_segments(df)

    assert "segmento" in df.columns
    assert df["segmento"].notna().all()
