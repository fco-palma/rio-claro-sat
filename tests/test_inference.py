import numpy as np
import pandas as pd
import pytest
from src.inference import DISCLAIMER_INSTITUCIONAL, MotorAlertaRioClaro


@pytest.fixture(scope="module")
def motor():
    return MotorAlertaRioClaro(models_dir="models")


def test_clasificacion_nivel_verde(motor):
    nivel, _ = motor.clasificar_alerta(q_pred_m3s=45.0, dq_actual_m3s_dia=5.0)
    assert nivel == "VERDE"


def test_clasificacion_nivel_amarillo_por_caudal(motor):
    nivel, motivo = motor.clasificar_alerta(q_pred_m3s=150.0, dq_actual_m3s_dia=10.0)
    assert nivel == "AMARILLO"
    assert "percentil 85" in motivo


def test_clasificacion_nivel_amarillo_por_ascenso_rapido(motor):
    nivel, motivo = motor.clasificar_alerta(q_pred_m3s=85.0, dq_actual_m3s_dia=75.0)
    assert nivel == "AMARILLO"
    assert "ascenso acelerado" in motivo


def test_clasificacion_nivel_rojo_desborde(motor):
    nivel, _ = motor.clasificar_alerta(q_pred_m3s=650.0, dq_actual_m3s_dia=120.0)
    assert nivel == "ROJO"


def test_inferencia_end_to_end_y_estructura_json(motor):
    df_feat = pd.read_parquet("data/processed/dataset_features.parquet")
    ventana_real = df_feat.iloc[-7:]
    salida = motor.predecir_desde_ventana(ventana_real)

    assert salida["alerta"]["nivel"] in ("VERDE", "AMARILLO", "ROJO")
    assert salida["hidrologia_m3s"]["caudal_pronosticado_t1"] >= 0.0
    assert salida["disclaimer_institucional"] == DISCLAIMER_INSTITUCIONAL


def test_validacion_ventana_incompleta_lanza_error(motor):
    df_incompleto = pd.DataFrame(np.zeros((5, len(motor.cols_X))), columns=motor.cols_X)
    with pytest.raises(ValueError, match="exactamente 7 días"):
        motor.predecir_desde_ventana(df_incompleto)