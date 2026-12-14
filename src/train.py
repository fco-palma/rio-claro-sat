import json
import os
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_recall_curve, r2_score
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from xgboost import XGBRegressor

def cargar_config(ruta_yaml: str = "config/params.yaml") -> dict:
    with open(ruta_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def nash_sutcliffe_efficiency(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Eficiencia hidrológica de Nash-Sutcliffe (NSE)."""
    num = np.sum((y_true - y_pred) ** 2)
    den = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - (num / den))

def evaluar_metricas(y_true: np.ndarray, y_pred: np.ndarray, nombre: str) -> dict:
    y_pred = np.clip(y_pred, 0.0, None)  # El caudal físico no puede ser negativo
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    nse = nash_sutcliffe_efficiency(y_true, y_pred)
    return {
        "modelo": nombre,
        "NSE": round(nse, 4),
        "RMSE_m3s": round(rmse, 3),
        "MAE_m3s": round(mae, 3),
        "R2": round(r2, 4),
    }

def construir_secuencias_continuas(
    X_scaled: np.ndarray,
    y_raw: np.ndarray,
    y_scaled: np.ndarray,
    q_t0_raw: np.ndarray,
    fechas: pd.DatetimeIndex,
    lookback: int = 7,
):
    """Construye ventanas 3D (samples, lookback, features) sin cruzar saltos de fechas."""
    X_seq, X_tab, y_r, y_s, q0_list, fechas_validas = [], [], [], [], [], []
    delta_esperado = pd.Timedelta(days=lookback - 1)

    for i in range(lookback - 1, len(fechas)):
        if (fechas[i] - fechas[i - lookback + 1]) == delta_esperado:
            X_seq.append(X_scaled[i - lookback + 1 : i + 1])
            X_tab.append(X_scaled[i])
            y_r.append(y_raw[i])
            y_s.append(y_scaled[i])
            q0_list.append(q_t0_raw[i])
            fechas_validas.append(fechas[i])

    return (
        np.array(X_seq, dtype=np.float32),
        np.array(X_tab, dtype=np.float32),
        np.array(y_r, dtype=np.float64),
        np.array(y_s, dtype=np.float32),
        np.array(q0_list, dtype=np.float64),
        pd.DatetimeIndex(fechas_validas),
    )

def crear_modelo_lstm(input_shape: tuple, seed: int = 42) -> Sequential:
    tf.keras.utils.set_random_seed(seed)
    model = Sequential(
        [
            Input(shape=input_shape),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(1, activation="linear"),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="huber", metrics=["mae"])
    return model

def entrenar_y_comparar(ruta_yaml: str = "config/params.yaml"):
    cfg = cargar_config(ruta_yaml)
    seed = cfg["proyecto"]["semilla_aleatoria"]
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    processed_dir = Path(cfg["datos"]["ruta_processed"])
    reports_dir = Path(cfg["datos"]["ruta_reports"])
    models_dir = Path("models")
    est_obj = cfg["cuenca"]["estacion_objetivo"]
    col_q_t0 = f"Q_{est_obj}_t0"

    df = pd.read_parquet(processed_dir / "dataset_features.parquet")
    bundle_x = joblib.load(models_dir / "scaler_X.joblib")
    scaler_X = bundle_x["scaler_X"]
    cols_X = bundle_x["cols_X"]
    scaler_y = joblib.load(models_dir / "scaler_y.joblib")

    # Separar particiones cronológicas definidas en OE2
    df_train = df[df["split"] == "train"].copy()
    df_test = df[df["split"] == "test_val"].copy()

    X_tr_sc = scaler_X.transform(df_train[cols_X])
    y_tr_raw = df_train["target_Q_t1"].values
    y_tr_sc = scaler_y.transform(df_train[["target_Q_t1"]]).ravel()

    X_te_sc = scaler_X.transform(df_test[cols_X])
    y_te_raw = df_test["target_Q_t1"].values
    y_te_sc = scaler_y.transform(df_test[["target_Q_t1"]]).ravel()

    # Alinear ventanas continuas (7 días) para evaluación justa entre todos los modelos
    lookback = 7
    X_tr_seq, X_tr_tab, y_tr_r, y_tr_s, _, _ = construir_secuencias_continuas(
        X_tr_sc, y_tr_raw, y_tr_sc, df_train[col_q_t0].values, df_train.index, lookback
    )
    X_te_seq, X_te_tab, y_te_r, _, q_te_persistencia, fechas_te = construir_secuencias_continuas(
        X_te_sc, y_te_raw, y_te_sc, df_test[col_q_t0].values, df_test.index, lookback
    )

    # Sub-partición interna (85/15) dentro de train para Early Stopping sin tocar test_val
    corte_es = int(len(X_tr_tab) * 0.85)
    X_fit_tab, y_fit_r, y_fit_s = X_tr_tab[:corte_es], y_tr_r[:corte_es], y_tr_s[:corte_es]
    X_val_tab, y_val_r, y_val_s = X_tr_tab[corte_es:], y_tr_r[corte_es:], y_tr_s[corte_es:]
    X_fit_seq, X_val_seq = X_tr_seq[:corte_es], X_tr_seq[corte_es:]

    resultados = []
    predicciones_te = pd.DataFrame({"FECHA": fechas_te, "Q_real_m3s": y_te_r})

    # 1. Línea Base 1: Persistencia Q_hat(t+1d) = Q(t)
    resultados.append(evaluar_metricas(y_te_r, q_te_persistencia, "Persistencia (Baseline)"))
    predicciones_te["Persistencia"] = q_te_persistencia

    # 2. Línea Base 2: Regresión Lineal Regularizada (Ridge)
    print("Entrenando Regresión Lineal (Ridge)...")
    ridge = Ridge(alpha=1.0, random_state=seed)
    ridge.fit(X_tr_tab, y_tr_r)
    pred_ridge = np.clip(ridge.predict(X_te_tab), 0.0, None)
    resultados.append(evaluar_metricas(y_te_r, pred_ridge, "Regresion_Lineal_Ridge"))
    predicciones_te["Ridge"] = pred_ridge
    joblib.dump(ridge, models_dir / "modelo_ridge.joblib")

    # 3. Random Forest
    print("Entrenando Random Forest...")
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_tr_tab, y_tr_r)
    pred_rf = np.clip(rf.predict(X_te_tab), 0.0, None)
    resultados.append(evaluar_metricas(y_te_r, pred_rf, "Random_Forest"))
    predicciones_te["Random_Forest"] = pred_rf
    joblib.dump(rf, models_dir / "modelo_rf.joblib")

    # 4. XGBoost con Early Stopping
    print("Entrenando XGBoost...")
    xgb = XGBRegressor(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        early_stopping_rounds=30,
        eval_metric="rmse",
        random_state=seed,
        n_jobs=-1,
    )
    xgb.fit(X_fit_tab, y_fit_r, eval_set=[(X_val_tab, y_val_r)], verbose=False)
    pred_xgb = np.clip(xgb.predict(X_te_tab), 0.0, None)
    resultados.append(evaluar_metricas(y_te_r, pred_xgb, "XGBoost"))
    predicciones_te["XGBoost"] = pred_xgb
    joblib.dump(xgb, models_dir / "modelo_xgb.joblib")

    # 5. Red Neuronal Recurrente LSTM (Keras + Dropout + Early Stopping)
    print("Entrenando Red Neuronal LSTM...")
    lstm = crear_modelo_lstm((lookback, X_tr_tab.shape[1]), seed=seed)
    es_cb = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    lstm.fit(
        X_fit_seq,
        y_fit_s,
        validation_data=(X_val_seq, y_val_s),
        epochs=120,
        batch_size=32,
        callbacks=[es_cb],
        verbose=0,
    )
    pred_lstm_sc = lstm.predict(X_te_seq, verbose=0)
    pred_lstm = np.clip(scaler_y.inverse_transform(pred_lstm_sc).ravel(), 0.0, None)
    resultados.append(evaluar_metricas(y_te_r, pred_lstm, "LSTM"))
    predicciones_te["LSTM"] = pred_lstm
    lstm.save(models_dir / "modelo_lstm.keras")

    # Tabla comparativa ordenada por NSE descendente
    df_comp = pd.DataFrame(resultados).sort_values(by="NSE", ascending=False)
    df_comp.to_csv(reports_dir / "comparacion_modelos_oe3.csv", index=False)
    predicciones_te.to_parquet(reports_dir / "predicciones_out_of_sample.parquet", index=False)

# Calibración estadística de umbrales (OE4) exclusivamente sobre TRAIN (cero leakage)
    p85_train = float(np.percentile(y_tr_r, 85))
    p95_train = float(np.percentile(y_tr_r, 95))
    p99_train = float(np.percentile(y_tr_r, 99))  # Caudal físico de desborde (596.35 m3/s)
    dq_pos = df_train[f"Q_{est_obj}_dQ_1d"]
    dq_pos = dq_pos[dq_pos > 0]
    dq_p90_train = float(np.percentile(dq_pos, 90))

    # Curva Precision-Recall en TRAIN para fijar umbral de disparo con margen de incertidumbre
    pred_tr_lstm = np.clip(
        scaler_y.inverse_transform(lstm.predict(X_tr_seq, verbose=0)).ravel(), 0.0, None
    )
    y_tr_rojo_bin = (y_tr_r >= p99_train).astype(int)
    precisions, recalls, thresholds = precision_recall_curve(y_tr_rojo_bin, pred_tr_lstm)

    beta = 1.5
    f_beta = ((1 + beta**2) * precisions[:-1] * recalls[:-1]) / (
        (beta**2 * precisions[:-1]) + recalls[:-1] + 1e-9
    )
    candidatos = np.where((recalls[:-1] >= 0.80) & (thresholds <= p99_train))[0]
    if len(candidatos) > 0:
        mejor_idx = candidatos[np.argmax(f_beta[candidatos])]
        umbral_disparo_rojo = float(thresholds[mejor_idx])
    else:
        umbral_disparo_rojo = float(p99_train * 0.88)

    ganador = df_comp.iloc[0].to_dict()
    metadata = {
        "modelo_ganador": ganador["modelo"],
        "metricas_ganador": ganador,
        "lookback_dias": lookback,
        "umbrales_calibrados_m3s": {
            "nivel_amarillo_P85": round(p85_train, 2),
            "nivel_amarillo_ascenso_dQ_P90": round(dq_p90_train, 2),
            "referencia_P95": round(p95_train, 2),
            "caudal_fisico_desborde_P99": round(p99_train, 2),
            "nivel_rojo_desborde_P99": round(umbral_disparo_rojo, 2),
        },
    }
    with open(models_dir / "metadata_modelo.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("MATRIZ COMPARATIVA DE MODELOS (EVALUACIÓN OUT-OF-SAMPLE 2017–2026)")
    print("=" * 72)
    print(df_comp.to_string(index=False))
    print("\n--- UMBRALES CALIBRADOS SOBRE TRAIN (OE4) ---")
    print(json.dumps(metadata["umbrales_calibrados_m3s"], indent=2))
    print(f"\n[OK] Modelo ganador: {ganador['modelo']} (NSE={ganador['NSE']}, RMSE={ganador['RMSE_m3s']} m3/s)")


if __name__ == "__main__":
    entrenar_y_comparar()