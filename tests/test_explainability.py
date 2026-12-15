import numpy as np
import pandas as pd
import pytest
from src.explainability import ExplicadorAlertaRioClaro, describir_feature

@pytest.fixture(scope="module")
def explicador():
    return ExplicadorAlertaRioClaro(models_dir="models", n_centroides_fondo=20)

def test_traduccion_nombres_hidrologicos():
    assert "Camarico" in describir_feature("Q_07372001_t0")
    assert "Vilches Alto" in describir_feature("PP_07374004_lag1")
    assert "tasa variación ΔQ 1d" in describir_feature("Q_07379002_dQ_1d")
    assert "Máximo puntual" in describir_feature("PP_cuenca_max_acum3d")

def test_consistencia_aditiva_shap_lstm(explicador):
    df_feat = pd.read_parquet("data/processed/dataset_features.parquet")
    ventana = df_feat.iloc[-7:]
    res = explicador.explicar_ventana_lstm(ventana, nsamples=120)

    suma_shap = sum(item["impacto_m3s"] for item in res["detalle_completo"])
    reconstruido = res["caudal_base_esperado_m3s"] + suma_shap

    # Axioma de eficiencia de Shapley: base_value + sum(shap) == predicción del modelo
    assert np.isclose(reconstruido, res["caudal_pronosticado_raw_m3s"], atol=1.0)
    assert len(res["top_impulsores_alza"]) > 0

def test_consistencia_aditiva_shap_xgboost(explicador):
    df_feat = pd.read_parquet("data/processed/dataset_features.parquet")
    ventana = df_feat.iloc[-7:]
    res = explicador.explicar_ventana_xgb(ventana)

    suma_shap = sum(item["impacto_m3s"] for item in res["detalle_completo"])
    reconstruido = res["caudal_base_esperado_m3s"] + suma_shap

    assert np.isclose(reconstruido, res["caudal_pronosticado_raw_m3s"], atol=0.5)