from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.stattools import adfuller

def cargar_config(ruta_yaml: str = "config/params.yaml") -> dict:
    with open(ruta_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def evaluar_adf(serie: pd.Series, nombre: str) -> dict:
    """Prueba de raíz unitaria Dickey-Fuller Aumentado (OE2)."""
    s = serie.dropna()
    res = adfuller(s, autolag="AIC", regression="c")
    return {
        "variable": nombre,
        "estadistico_adf": round(float(res[0]), 4),
        "p_valor": round(float(res[1]), 6),
        "es_estacionaria_5pct": bool(res[1] < 0.05),
    }    

def calcular_ccf_lags(df: pd.DataFrame, col_x: str, col_y: str, max_lag: int = 7) -> dict:
    """Correlación cruzada entre predictor X(t-k) y caudal objetivo Y(t)."""
    resultados = {}
    for k in range(0, max_lag + 1):
        corr = df[col_x].shift(k).corr(df[col_y])
        resultados[f"lag_{k}d"] = round(float(corr), 4) if pd.notna(corr) else np.nan
    return resultados

def calcular_ccf_lags(df: pd.DataFrame, col_x: str, col_y: str, max_lag: int = 7) -> dict:
    """Correlación cruzada entre predictor X(t-k) y caudal objetivo Y(t)."""
    resultados = {}
    for k in range(0, max_lag + 1):
        corr = df[col_x].shift(k).corr(df[col_y])
        resultados[f"lag_{k}d"] = round(float(corr), 4) if pd.notna(corr) else np.nan
    return resultados


def construir_dataset_features(ruta_yaml: str = "config/params.yaml") -> pd.DataFrame:
    cfg = cargar_config(ruta_yaml)
    interim_dir = Path(cfg["datos"]["ruta_interim"])
    processed_dir = Path(cfg["datos"]["ruta_processed"])
    reports_dir = Path(cfg["datos"]["ruta_reports"])
    models_dir = Path("models")

    for d in (processed_dir, reports_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    df_long = pd.read_parquet(interim_dir / "series_rio_claro_auditadas.parquet")
    df_long["FECHA"] = pd.to_datetime(df_long["FECHA"])

    est_obj = cfg["cuenca"]["estacion_objetivo"]
    ests_q_in = cfg["cuenca"]["estaciones_caudal_entrada"]
    ests_pp_in = cfg["cuenca"]["estaciones_lluvia_entrada"]
    max_gap = cfg["auditoria"]["max_brecha_imputacion_dias"]
    horizonte = cfg["auditoria"]["horizonte_pronostico_dias"]

    # 1. Pivotar caudales y precipitaciones seleccionadas
    todas_q = [est_obj] + ests_q_in
    df_q = (
        df_long[(df_long["variable"] == "Q_m3s") & (df_long["codigo_bna"].isin(todas_q))]
        .pivot(index="FECHA", columns="codigo_bna", values="valor")
        .add_prefix("Q_")
    )

    df_pp = (
        df_long[(df_long["variable"] == "PP_mm") & (df_long["codigo_bna"].isin(ests_pp_in))]
        .pivot(index="FECHA", columns="codigo_bna", values="valor")
        .add_prefix("PP_")
    )

    df = df_q.join(df_pp, how="outer").sort_index()
    df = df.loc[cfg["modelamiento"]["fecha_inicio_modelo"] :]

    # Reindexar calendario diario estricto
    idx_completo = pd.date_range(df.index.min(), df.index.max(), freq="D")
    df = df.reindex(idx_completo)
    df.index.name = "FECHA"

    # Diagnóstico específico de cortes en 2023 en estación objetivo
    col_q_obj = f"Q_{est_obj}"
    q_2023_nulos = df.loc["2023-01-01":"2023-12-31", col_q_obj].isna()
    print(f"Días sin dato en {col_q_obj} durante 2023: {int(q_2023_nulos.sum())} de 365")

    # 2. Imputación lineal controlada SOLO en brechas <= max_gap (3 días)
    cols_q = [c for c in df.columns if c.startswith("Q_")]
    cols_pp = [c for c in df.columns if c.startswith("PP_")]

    nulos_antes = df[cols_q].isna()
    df[cols_q] = df[cols_q].interpolate(method="linear", limit=max_gap, limit_area="inside")
    df["flag_imputado_Q"] = (nulos_antes & df[cols_q].notna()).any(axis=1).astype(int)

    # En precipitación, brechas <= 3 días se interpolan y se acotan a >= 0
    df[cols_pp] = (
        df[cols_pp]
        .interpolate(method="linear", limit=max_gap, limit_area="inside")
        .clip(lower=0.0)
    )

    # 3. Pruebas estadísticas OE2 (ADF y Correlación Cruzada CCF)
    resultados_adf = [evaluar_adf(df[c], c) for c in cols_q]
    pd.DataFrame(resultados_adf).to_csv(reports_dir / "pruebas_estacionariedad_adf.csv", index=False)

    # Lluvia media espacial de la cuenca (requiere al menos 3 estaciones activas en el día)
    estaciones_activas_pp = df[cols_pp].notna().sum(axis=1)
    df["PP_cuenca_mean"] = df[cols_pp].mean(axis=1).where(estaciones_activas_pp >= 3)
    df["PP_cuenca_max"] = df[cols_pp].max(axis=1)

    ccf_filas = []
    for col_pred in [f"Q_{c}" for c in ests_q_in if f"Q_{c}" in df.columns] + ["PP_cuenca_mean"]:
        fila = {"predictor": col_pred}
        fila.update(calcular_ccf_lags(df, col_pred, col_q_obj, max_lag=7))
        ccf_filas.append(fila)
    df_ccf = pd.DataFrame(ccf_filas)
    df_ccf.to_csv(reports_dir / "correlacion_cruzada_ccf.csv", index=False)

    print("\n--- CORRELACIÓN CRUZADA (CCF) CONTRA CAUDAL EN RAUQUÉN ---")
    print(df_ccf.to_string(index=False))

    # 4. Ingeniería de Características (Features en t para predecir t + horizonte)
    feat = pd.DataFrame(index=df.index)
    feat["flag_imputado_Q"] = df["flag_imputado_Q"]

    # Variable objetivo: Q_Rauquen(t + 1 día)
    feat["target_Q_t1"] = df[col_q_obj].shift(-horizonte)

    # Rezagos y tasa de cambio (dQ/dt) para estaciones fluviométricas
    lags = cfg["modelamiento"]["lags_dias"]
    for cq in cols_q:
        feat[f"{cq}_t0"] = df[cq]
        feat[f"{cq}_dQ_1d"] = df[cq] - df[cq].shift(1)
        feat[f"{cq}_dQ_2d"] = df[cq] - df[cq].shift(2)
        for lag in lags:
            feat[f"{cq}_lag{lag}"] = df[cq].shift(lag)

    # Lluvia actual, rezagos y acumulados móviles (humedad antecedente del suelo)
    for col_lluvia in ["PP_cuenca_mean", "PP_cuenca_max", "PP_07378002", "PP_07374004"]:
        if col_lluvia in df.columns:
            feat[f"{col_lluvia}_t0"] = df[col_lluvia]
            for lag in [1, 2, 3]:
                feat[f"{col_lluvia}_lag{lag}"] = df[col_lluvia].shift(lag)
            for win in cfg["modelamiento"]["ventanas_moviles_dias"]:
                feat[f"{col_lluvia}_acum{win}d"] = df[col_lluvia].rolling(win, min_periods=1).sum()

    # Estacionalidad cíclica (proxy térmico / régimen pluvio-nival)
    mes = feat.index.month
    feat["mes_sin"] = np.sin(2 * np.pi * mes / 12.0)
    feat["mes_cos"] = np.cos(2 * np.pi * mes / 12.0)

    # Eliminar filas con NaN (descarta automáticamente cortes largos como mid-2023)
    feat_limpio = feat.dropna().copy()

    # 5. Partición cronológica estricta (80% Train / 20% Test-Val)
    n_total = len(feat_limpio)
    idx_corte = int(n_total * cfg["modelamiento"]["proporcion_train"])
    fecha_corte = feat_limpio.index[idx_corte]

    feat_limpio["split"] = "train"
    feat_limpio.iloc[idx_corte:, feat_limpio.columns.get_loc("split")] = "test_val"

    cols_X = [c for c in feat_limpio.columns if c not in ("target_Q_t1", "split")]

    # Ajustar MinMaxScaler EXCLUSIVAMENTE sobre train (cero data leakage)
    train_mask = feat_limpio["split"] == "train"
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    scaler_X.fit(feat_limpio.loc[train_mask, cols_X])
    scaler_y.fit(feat_limpio.loc[train_mask, ["target_Q_t1"]])

    joblib.dump({"scaler_X": scaler_X, "cols_X": cols_X}, models_dir / "scaler_X.joblib")
    joblib.dump(scaler_y, models_dir / "scaler_y.joblib")

    ruta_salida = processed_dir / "dataset_features.parquet"
    feat_limpio.to_parquet(ruta_salida)

    print(f"\n[OK] Dataset procesado guardado en: {ruta_salida}")
    print(f"Total muestras válidas: {n_total} días | Corte cronológico 80/20: {fecha_corte.strftime('%Y-%m-%d')}")
    print(f"Train: {int(train_mask.sum())} días | Test/Val: {int((~train_mask).sum())} días")
    print(f"Total predictores (features): {len(cols_X)}")
    return feat_limpio

if __name__ == "__main__":
    construir_dataset_features()