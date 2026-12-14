import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

DISCLAIMER_INSTITUCIONAL = (
    "AVISO EXPERIMENTAL: Este pronóstico proviene de un prototipo académico de apoyo "
    "analítico desarrollado en la Universidad Católica del Maule (UCM). No constituye "
    "una alerta oficial y no reemplaza bajo ninguna circunstancia los avisos emitidos "
    "por SENAPRED, la Dirección General de Aguas (DGA) ni la Ilustre Municipalidad de Talca."
)

class MotorAlertaRioClaro:
    """ MOTOR DE INTERFERENCIA HIDROLOGICA Y CLASIFICACION TIPO SEMAFORO (OE4) """

    def __init__(self, models_dir: str = "models"):
        base = Path(models_dir)
        with open(base / "metadata_modelo.json", "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        bundle_x = joblib.load(base / "scaler_X.joblib")
        self.scaler_X = bundle_x["scaler_X"]
        self.cols_X = bundle_x["cols_X"]
        self.scaler_y = joblib.load(base / "scaler_y.joblib")
        self.modelo = tf.keras.models.load_model(base / "modelo_lstm.keras")

        self.lookback = int(self.metadata["lookback_dias"])
        self.umbrales = self.metadata["umbrales_calibrados_m3s"]

    def clasificar_alerta(
            self, q_pred_m3s: float, dq_actual_m3s_dia: float
    ) -> tuple[str, str]:
        """ CLASIFICA EL PRONOSTICO EN VERDE, AMARILLO o ROJO SEGUN UMBRALES OE4 """
        u_rojo = self.umbrales["nivel_rojo_desborde_P99"]
        u_amarillo_q = self.umbrales["nivel_amarillo_P85"]
        u_amarillo_dq = self.umbrales["nivel_amarillo_ascenso_dQ_P90"]

        if q_pred_m3s >= u_rojo:
            return (
                "ROJO",
                f"Caudal pronosticado ({q_pred_m3s:.2f} m3/s) alcanza o supera umbral crítico de desborde ({u_rojo} m3/s).",
            )
        if q_pred_m3s >= u_amarillo_q and dq_actual_m3s_dia >= u_amarillo_dq:
            return (
                "AMARILLO",
                f"Caudal sobre P85 ({u_amarillo_q} m3/s) y tasa de ascenso acelerado ({dq_actual_m3s_dia:.2f} m3/s/día).",
            )
        if q_pred_m3s >= u_amarillo_q:
            return (
                "AMARILLO",
                f"Caudal pronosticado ({q_pred_m3s:.2f} m3/s) supera el percentil 85 histórico ({u_amarillo_q} m3/s).",
            )
        if dq_actual_m3s_dia >= u_amarillo_dq:
            return (
                "AMARILLO",
                f"Tasa de ascenso acelerado ({dq_actual_m3s_dia:.2f} m3/s/día >= {u_amarillo_dq} m3/s/día).",
            )
        return (
            "VERDE",
            "Régimen fluvial dentro de parámetros normales (< P85 y sin ascenso súbito).",
        )

    def predecir_desde_ventana(self, df_ventana: pd.DataFrame) -> dict:
        """ RECIBE LOS ULTIMOS 7 DIAS DE FEATURES Y RETORNA EL DICCIONARIO JSON DE ALERTA """
        if len(df_ventana) != self.lookback:
            raise ValueError(
                f"La ventana debe tener exactamente {self.lookback} días; recibidos: {len(df_ventana)}"
            )

        faltantes = [c for c in self.cols_X if c not in df_ventana.columns]
        if faltantes:
            raise ValueError(f"Faltan columnas requeridas en la entrada: {faltantes[:5]}")

        X_sc = self.scaler_X.transform(df_ventana[self.cols_X])
        X_seq = np.expand_dims(X_sc.astype(np.float32), axis=0)

        pred_sc = self.modelo.predict(X_seq, verbose=0)
        q_pred = float(np.clip(self.scaler_y.inverse_transform(pred_sc)[0, 0], 0.0, None))

        ultima_fila = df_ventana.iloc[-1]
        q_actual = float(ultima_fila.get("Q_07379002_t0", np.nan))
        dq_actual = float(ultima_fila.get("Q_07379002_dQ_1d", 0.0))
        fecha_ref = (
            df_ventana.index[-1].strftime("%Y-%m-%d")
            if isinstance(df_ventana.index, pd.DatetimeIndex)
            else str(ultima_fila.name)
        )

        nivel, motivo = self.clasificar_alerta(q_pred, dq_actual)

        return {
            "timestamp_emision_utc": datetime.now(timezone.utc).isoformat(),
            "fecha_base_observacion": fecha_ref,
            "horizonte_pronostico": "t + 1 día (24h)",
            "estacion_objetivo": {
                "codigo_bna": "07379002",
                "nombre": "RIO CLARO EN RAUQUEN (TRAMO URBANO TALCA)",
            },
            "modelo_activo": self.metadata["modelo_ganador"],
            "hidrologia_m3s": {
                "caudal_observado_t0": round(q_actual, 2),
                "tasa_ascenso_actual_dQ": round(dq_actual, 2),
                "caudal_pronosticado_t1": round(q_pred, 2),
            },
            "alerta": {
                "nivel": nivel,
                "criterio_activacion": motivo,
                "umbrales_referencia_m3s": self.umbrales,
            },
            "disclaimer_institucional": DISCLAIMER_INSTITUCIONAL,
        }

if __name__ == "__main__":
    df_feat = pd.read_parquet("data/processed/dataset_features.parquet")
    motor = MotorAlertaRioClaro()
    resultado_json = motor.predecir_desde_ventana(df_feat.iloc[-7:])
    print(json.dumps(resultado_json, indent=2, ensure_ascii=False))