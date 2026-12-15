import json
import os
import re
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import tensorflow as tf

NOMBRES_ESTACIONES ={
    "07379002": "Río Claro en Rauquén (Talca)",
    "07372001": "Río Claro en Camarico (aguas arriba)",
    "07374001": "Río Lircay en Las Rastras (tributario)",
    "07378002": "Pluviómetro Talca U.C.",
    "07374004": "Pluviómetro Vilches Alto (precordillera)",
    "07378003": "Pluviómetro Colorado",
    "07374005": "Pluviómetro Huapi",
    "07373003": "Pluviómetro El Guindo",
    "07373004": "Pluviómetro San Rafael",
    "cuenca_mean": "Promedio areal cuenca Río Claro",
    "cuenca_max": "Máximo puntual cuenca Río Claro",
}

def describir_feature(col: str) -> str:
    """ CONVIERTE EL NOMBRE TECNICO DE UNA COLUMNA EN UNA ETIQUETA HIDROLOGICA LEGIBLE """
    if col.startswith("Q_"):
        prefijo = "Caudal"
        resto = col[2:]
    elif col.startswith("PP_"):
        prefijo = "Lluvia"
        resto = col[3:]
    elif col.startswith("TMED_"):
        prefijo = "Temp. media"
        resto = col[5:]
    elif col.startswith("TMAX_"):
        prefijo = "Temp. máxima"
        resto = col[5:]
    elif col.startswith("TMIN_"):
        prefijo = "Temp. mínima"
        resto = col[5:]
    else:
        return col

    estacion_txt = ""
    temporal_txt = resto
    for cod, nombre in NOMBRES_ESTACIONES.items():
        if resto.startswith(cod):
            estacion_txt = nombre
            temporal_txt = resto[len(cod) :].lstrip("_")
            break

    if not estacion_txt:
        return col

    if temporal_txt in ("", "t0"):
        sufijo = "hoy (t0)"
    elif temporal_txt.startswith("lag"):
        dias = temporal_txt.replace("lag", "")
        sufijo = f"hace {dias}d (lag {dias})"
    elif temporal_txt.startswith("dQ_"):
        dias = temporal_txt.replace("dQ_", "")
        sufijo = f"tasa variación ΔQ {dias}"
    elif m := re.match(r"^(mean|sum|acum|max|std)_?(\d+)d$", temporal_txt):
        operacion = {
            "mean": "promedio",
            "sum": "acumulado",
            "acum": "acumulado",
            "max": "máximo",
            "std": "variabilidad",
        }[m.group(1)]
        sufijo = f"{operacion} {m.group(2)} días"
    else:
        sufijo = temporal_txt

    return f"{prefijo} {estacion_txt} [{sufijo}]"

class ExplicadorAlertaRioClaro:
    """ MOTOR DE EXPLICABILIDAD (XAI) BASADO EN VALORES SHAP EN UNIDADES FISICAS (m³/s) """

    def __init__(
        self,
        models_dir: str = "models",
        dataset_path: str = "data/processed/dataset_features.parquet",
        n_centroides_fondo: int = 40,
        seed: int = 42
        ):
            base = Path(models_dir)
            with open(base / "metadata_modelo.json", "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

            bundle_x = joblib.load(base / "scaler_X.joblib")
            self.scaler_X = bundle_x["scaler_X"]
            self.cols_X = bundle_x["cols_X"]
            self.scaler_y = joblib.load(base / "scaler_y.joblib")

            self.modelo_lstm = tf.keras.models.load_model(base / "modelo_lstm.keras")
            self.modelo_xgb = joblib.load(base / "modelo_xgb.joblib")
            self.lookback = int(self.metadata["lookback_dias"])

            df = pd.read_parquet(dataset_path)
            df_train = df[df["split"] == "train"]
            X_train_sc = self.scaler_X.transform(df_train[self.cols_X]).astype(np.float32)

            np.random.seed(seed)
            self.fondo_kmeans = shap.kmeans(X_train_sc, n_centroides_fondo)
            self.explainer_xgb = shap.TreeExplainer(self.modelo_xgb)

    def explicar_ventana_lstm(
        self, df_ventana: pd.DataFrame, nsamples: int = 160
    ) -> dict:
        """
        CALCULA VALORES SHAP EXACTOS EN m³/s SOBRE EL MODELO GANADOR LSTM.
        MANTIENE LOS DIAS t-6..t-1 COMO CONTEXTO TEMPORAL Y ATRIBUYE EL PRONOSTICO t+1d
        A LAS 59 VARABLES HIDROMETEOROLOGICAS DEL DIA DE OBSERVACION t0
        """
        if len(df_ventana) != self.lookback:
            raise ValueError(
                f"La ventana debe tener {self.lookback} días; recibidos: {len(df_ventana)}"
            )

        X_win_sc = self.scaler_X.transform(df_ventana[self.cols_X]).astype(np.float32)
        contexto_previo = X_win_sc[:-1]
        x_actual_sc = X_win_sc[-1:].copy()

        def predecir_lstm_m3s(X_t0_batch: np.ndarray) -> np.ndarray:
            n = X_t0_batch.shape[0]
            ctx_rep = np.repeat(contexto_previo[np.newaxis, :, :], n, axis=0)
            seq_batch = np.concatenate(
                [ctx_rep, X_t0_batch[:, np.newaxis, :].astype(np.float32)], axis=1
            )
            pred_sc = self.modelo_lstm.predict(seq_batch, verbose=0)
            return self.scaler_y.inverse_transform(pred_sc).ravel()

        explainer = shap.KernelExplainer(predecir_lstm_m3s, self.fondo_kmeans)
        shap_vals = explainer.shap_values(x_actual_sc, nsamples=nsamples, silent=True)
        shap_1d = np.array(shap_vals).reshape(-1)
        base_val = float(np.array(explainer.expected_value).reshape(-1)[0])
        pred_raw = float(predecir_lstm_m3s(x_actual_sc)[0])

        return self._empaquetar_explicacion(
            modelo_nombre="LSTM",
            df_ventana=df_ventana,
            shap_1d=shap_1d,
            base_val=base_val,
            pred_raw=pred_raw,
        )

    def explicar_ventana_xgb(self, df_ventana: pd.DataFrame) -> dict:
        """ CALCULAR VALORES TREESHAP EN m³/s SOBRE EL MODELO XGBOOST """
        if len(df_ventana) != self.lookback:
            raise ValueError(
                f"La ventana debe tener {self.lookback} días; recibidos: {len(df_ventana)}"
            )

        X_win_sc = self.scaler_X.transform(df_ventana[self.cols_X]).astype(np.float32)
        x_actual_sc = X_win_sc[-1:]

        shap_vals = self.explainer_xgb.shap_values(x_actual_sc)
        shap_1d = np.array(shap_vals).reshape(-1)
        base_val = float(np.array(self.explainer_xgb.expected_value).reshape(-1)[0])
        pred_raw = float(self.modelo_xgb.predict(x_actual_sc)[0])

        return self._empaquetar_explicacion(
            modelo_nombre="XGBoost",
            df_ventana=df_ventana,
            shap_1d=shap_1d,
            base_val=base_val,
            pred_raw=pred_raw,
        )

    def _empaquetar_explicacion(
        self,
        modelo_nombre: str,
        df_ventana: pd.DataFrame,
        shap_1d: np.ndarray,
        base_val: float,
        pred_raw: float,
    ) -> dict:
        ultima_fila = df_ventana.iloc[-1]
        fecha_ref = (
            df_ventana.index[-1].strftime("%Y-%m-%d")
            if isinstance(df_ventana.index, pd.DatetimeIndex)
            else str(ultima_fila.name)
        )

        registros = []
        for idx, col in enumerate(self.cols_X):
            registros.append(
                {
                    "feature": col,
                    "descripcion": describir_feature(col),
                    "valor_observado": round(float(ultima_fila[col]), 3),
                    "impacto_m3s": round(float(shap_1d[idx]), 3),
                    "impacto_abs_m3s": abs(float(shap_1d[idx])),
                }
            )

        df_imp = pd.DataFrame(registros).sort_values("impacto_abs_m3s", ascending=False)
        alza = df_imp[df_imp["impacto_m3s"] > 0].head(5).drop(columns=["impacto_abs_m3s"])
        baja = df_imp[df_imp["impacto_m3s"] < 0].head(3).drop(columns=["impacto_abs_m3s"])

        return {
            "modelo_explicado": modelo_nombre,
            "fecha_base_observacion": fecha_ref,
            "caudal_base_esperado_m3s": round(base_val, 2),
            "caudal_pronosticado_raw_m3s": round(pred_raw, 2),
            "caudal_pronosticado_t1_m3s": round(max(0.0, pred_raw), 2),
            "aporte_neto_escenario_m3s": round(pred_raw - base_val, 2),
            "top_impulsores_alza": alza.to_dict(orient="records"),
            "top_factores_atenuantes": baja.to_dict(orient="records"),
            "detalle_completo": df_imp.drop(columns=["impacto_abs_m3s"]).to_dict(orient="records"),
        }

    def analizar_importancia_global(
        self, dataset_path: str = "data/processed/dataset_features.parquet"
    ) -> pd.DataFrame:
        """Calcula importancia global SHAP (m³/s) sobre todo el conjunto out-of-sample (2017–2026)."""
        df = pd.read_parquet(dataset_path)
        df_test = df[df["split"] == "test_val"]
        X_test_sc = self.scaler_X.transform(df_test[self.cols_X]).astype(np.float32)

        shap_matrix = self.explainer_xgb.shap_values(X_test_sc)
        mean_abs = np.mean(np.abs(shap_matrix), axis=0)

        df_global = pd.DataFrame(
            {
                "feature": self.cols_X,
                "descripcion": [describir_feature(c) for c in self.cols_X],
                "importancia_media_m3s": np.round(mean_abs, 4),
            }
        ).sort_values("importancia_media_m3s", ascending=False)

        return df_global

def graficar_explicacion_local(explicacion: dict, ruta_salida: Path, top_n: int = 10):
    """ GENERAR GRAFICO HORIZONTAL DE CONTRIBUCIONES SHAP (m³/s) PARA UNA ALERTA PUNTUAL """
    df_det = pd.DataFrame(explicacion["detalle_completo"]).head(top_n).iloc[::-1]
    colores = ["#d62828" if v >= 0 else "#1d3557" for v in df_det["impacto_m3s"]]

    plt.figure(figsize=(10, 5.2))
    bars = plt.barh(df_det["descripcion"], df_det["impacto_m3s"], color=colores)
    plt.axvline(0, color="black", linewidth=0.9)

    for bar, val in zip(bars, df_det["impacto_m3s"]):
        offset = 3.0 if val >= 0 else -3.0
        ha = "left" if val >= 0 else "right"
        plt.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.1f} m³/s",
            va="center",
            ha=ha,
            fontsize=8.5,
        )

    plt.title(
        f"Explicabilidad SHAP ({explicacion['modelo_explicado']}) — "
        f"Fecha base: {explicacion['fecha_base_observacion']}\n"
        f"Base esperada: {explicacion['caudal_base_esperado_m3s']} m³/s  →  "
        f"Pronóstico (t+1d): {explicacion['caudal_pronosticado_t1_m3s']} m³/s"
    )
    plt.xlabel("Contribución al caudal pronosticado (m³/s)")
    plt.margins(x=0.18)
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(ruta_salida, dpi=200)
    plt.close()

def graficar_importancia_global(df_global: pd.DataFrame, ruta_salida: Path, top_n: int = 12):
    """ GENERA GRAFICO DE IMPORTANCIA GLOBAL DE PREDICTORES EN LA CUENCA DEL RIO CLARO  """
    df_top = df_global.head(top_n).iloc[::-1]

    plt.figure(figsize=(10, 5.2))
    plt.barh(df_top["descripcion"], df_top["importancia_media_m3s"], color="#2b5c8f")
    plt.title("Importancia Global SHAP en Cuenca Río Claro (Out-of-Sample 2017–2026)")
    plt.xlabel("Impacto medio absoluto |SHAP| sobre el pronóstico (m³/s)")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(ruta_salida, dpi=200)
    plt.close()

def ejecutar_auditoria_xai():
    reports_xai = Path("reports/xai")
    reports_xai.mkdir(parents=True, exist_ok=True)

    df_feat = pd.read_parquet("data/processed/dataset_features.parquet")
    df_feat.index = pd.to_datetime(df_feat.index)

    print("Inicializando motor de explicabilidad SHAP (LSTM + XGBoost)...")
    explicador = ExplicadorAlertaRioClaro()

    # 1. IMPORTANCIA GLOBAL EN OUT-OF-SAMPLE
    df_global = explicador.analizar_importancia_global()
    df_global.to_csv(reports_xai / "ranking_importancia_features.csv", index=False, encoding="utf-8-sig")
    graficar_importancia_global(df_global, reports_xai / "importancia_global_shap.png")

    print("\n--- TOP 10 VARIABLES MÁS INFLUYENTES EN LA CUENCA (SHAP GLOBAL) ---")
    print(df_global.head(10).to_string(index=False))

    # 2. EXPLICACION LOCAL DEL MODELO GANADOR LSTM SOBRE LA CRECIDA DEL 2026-07-31 (NIVEL ROJO)
    ventana_ultima = df_feat.iloc[-7:]
    exp_lstm = explicador.explicar_ventana_lstm(ventana_ultima, nsamples=180)
    graficar_explicacion_local(
        exp_lstm, reports_xai / f"explicacion_lstm_{exp_lstm['fecha_base_observacion']}.png"
    )

    with open(
        reports_xai / f"explicacion_lstm_{exp_lstm['fecha_base_observacion']}.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(exp_lstm, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print(f"EXPLICACIÓN LOCAL DEL MODELO GANADOR ({exp_lstm['modelo_explicado']}) — {exp_lstm['fecha_base_observacion']}")
    print("=" * 78)
    print(f"Caudal base esperado (promedio histórico): {exp_lstm['caudal_base_esperado_m3s']} m³/s")
    print(f"Caudal pronosticado (t + 1 día):           {exp_lstm['caudal_pronosticado_t1_m3s']} m³/s")
    print(f"Aporte neto de las condiciones de hoy:     {exp_lstm['aporte_neto_escenario_m3s']:+.2f} m³/s")
    print("\nPrincipales impulsores al alza:")
    print(pd.DataFrame(exp_lstm["top_impulsores_alza"]).to_string(index=False))
    print(f"\n[OK] Reportes y gráficos XAI guardados en: {reports_xai.resolve()}")

if __name__ == "__main__":
    ejecutar_auditoria_xai()