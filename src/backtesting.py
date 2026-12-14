import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def ejecutar_backtesting():
    reports_dir = Path("reports")
    models_dir = Path("models")

    with open(models_dir / "metadata_modelo.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    umbral_fisico_rojo = meta["umbrales_calibrados_m3s"].get(
        "caudal_fisico_desborde_P99", 596.35
    )
    umbral_disparo_rojo = meta["umbrales_calibrados_m3s"]["nivel_rojo_desborde_P99"]

    df_pred = pd.read_parquet(reports_dir / "predicciones_out_of_sample.parquet")
    df_pred["FECHA"] = pd.to_datetime(df_pred["FECHA"])

    # 1. Realidad física: días en que el río superó la cota real de desborde (596.35 m3/s)
    y_true_bin = (df_pred["Q_real_m3s"] >= umbral_fisico_rojo).astype(int)

    modelos_disponibles = [
        c for c in ["LSTM", "XGBoost", "Random_Forest", "Ridge", "Persistencia"]
        if c in df_pred.columns
    ]

    filas_clasif = []
    for modelo in modelos_disponibles:
        # 2. Alarma del modelo: se activa al superar el umbral calibrado con margen (558.76 m3/s)
        y_pred_bin = (df_pred[modelo] >= umbral_disparo_rojo).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()

        rec = recall_score(y_true_bin, y_pred_bin, zero_division=0)
        prec = precision_score(y_true_bin, y_pred_bin, zero_division=0)
        f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)
        acc = accuracy_score(y_true_bin, y_pred_bin)

        filas_clasif.append(
            {
                "modelo": modelo,
                "VP": int(tp),
                "FN": int(fn),
                "FP": int(fp),
                "VN": int(tn),
                "Sensibilidad_Recall_pct": round(rec * 100, 2),
                "Precision_pct": round(prec * 100, 2),
                "F1_Score": round(f1, 4),
                "Accuracy_complementaria_pct": round(acc * 100, 2),
                "Cumple_Metas_OE5": bool((rec >= 0.70) and (f1 >= 0.60)),
            }
        )

    df_clasif = pd.DataFrame(filas_clasif)
    df_clasif.to_csv(reports_dir / "backtesting_clasificacion_nivel_rojo.csv", index=False)

    print("=" * 88)
    print(
        f"BACKTESTING NIVEL ROJO (DESBORDE REAL >= {umbral_fisico_rojo} m3/s | "
        f"DISPARO MODELO >= {umbral_disparo_rojo} m3/s)"
    )
    print("=" * 88)
    print(df_clasif.to_string(index=False))

    # 3. Análisis puntual de los días reales de desborde (Q_real >= umbral_fisico_rojo)
    extremos = df_pred[df_pred["Q_real_m3s"] >= umbral_fisico_rojo].sort_values("FECHA")
    print("\n--- DETALLE DE DÍAS CON CAUDAL REAL EN NIVEL ROJO (OUT-OF-SAMPLE) ---")
    print(extremos[["FECHA", "Q_real_m3s", "LSTM", "XGBoost", "Persistencia"]].to_string(index=False))

    # 4. Gráfico: Hidrograma comparativo sobre la crecida extrema de julio 2026
    ventana_evento = df_pred[
        (df_pred["FECHA"] >= "2026-07-12") & (df_pred["FECHA"] <= "2026-08-03")
    ]
    if not ventana_evento.empty:
        plt.figure(figsize=(11, 5))
        plt.plot(
            ventana_evento["FECHA"],
            ventana_evento["Q_real_m3s"],
            label="Caudal Observado DGA (Rauquén)",
            color="black",
            linewidth=2.2,
        )
        plt.plot(
            ventana_evento["FECHA"],
            ventana_evento["LSTM"],
            label="Pronóstico LSTM (t + 1 día)",
            color="#d62728",
            linestyle="--",
            linewidth=2.0,
        )
        plt.plot(
            ventana_evento["FECHA"],
            ventana_evento["Persistencia"],
            label="Línea Base Persistencia",
            color="#7f7f7f",
            linestyle=":",
            linewidth=1.5,
        )
        plt.axhline(
            umbral_fisico_rojo,
            color="darkred",
            alpha=0.7,
            linestyle="-.",
            label=f"Cota Física Desborde ({umbral_fisico_rojo} m³/s)",
        )
        plt.axhline(
            umbral_disparo_rojo,
            color="orange",
            alpha=0.8,
            linestyle="--",
            label=f"Umbral Disparo Alerta ({umbral_disparo_rojo} m³/s)",
        )
        plt.title("Validación Retrospectiva (Backtesting) - Crecida Julio 2026 en Río Claro")
        plt.ylabel("Caudal (m³/s)")
        plt.xlabel("Fecha")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        ruta_png = reports_dir / "hidrograma_backtesting_julio2026.png"
        plt.savefig(ruta_png, dpi=200)
        plt.close()
        print(f"\n[OK] Hidrograma guardado en: {ruta_png}")


if __name__ == "__main__":
    ejecutar_backtesting()