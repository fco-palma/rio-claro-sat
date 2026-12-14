# Sistema Predictivo Basado en IA para Anticipación de Crecidas — Río Claro (Talca)

Prototipo académico de Sistema de Alerta Temprana (SAT) hidrológico desarrollado en la carrera de **Ingeniería de Ejecución en Computación e Informática (Universidad Católica del Maule)**.

> **AVISO INSTITUCIONAL:** Este software constituye una herramienta experimental de apoyo analítico y **no reemplaza** los avisos oficiales emitidos por **SENAPRED**, la **Dirección General de Aguas (DGA)** ni la **Ilustre Municipalidad de Talca**.

## Resultados Principales (Validación Out-of-Sample 2017–2026)

| Modelo | NSE | RMSE (m³/s) | MAE (m³/s) | Sensibilidad Nivel Rojo | Puntaje F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LSTM (Seleccionado)** | **0.9373** | **22.841** | 10.238 | **72.73%** | **0.7273** |
| XGBoost | 0.9320 | 23.780 | 7.530 | 72.73% | 0.8000 |
| Random Forest | 0.9292 | 24.261 | 6.543 | 54.55% | 0.6667 |
| Regresión Ridge | 0.8236 | 38.304 | 16.983 | 54.55% | 0.6667 |
| Persistencia (Baseline) | 0.5595 | 60.528 | 13.487 | 36.36% | 0.3636 |

## Ejecución Paso a Paso

```bash
pip install -r requirements.txt
python src/parser_dga.py      # OE1: Auditoría y Matriz de Calidad
python src/features.py        # OE2: EDA, ADF, CCF y matrices sin data leakage
python src/train.py           # OE3: Entrenamiento y calibración de umbrales
python src/backtesting.py     # OE5: Validación retrospectiva e hidrogramas
python src/inference.py       # OE4: Emisión de alerta estructurada en JSON
python -m pytest -v           # Pruebas unitarias automatizadas
```

## Guía de Replicabilidad en Otras Cuencas

Para adaptar esta arquitectura a otra cuenca pluvial chilena:
1. Descargar las series históricas DGA en `data/raw/`.
2. Actualizar en `config/params.yaml` el `prefijo_bna_principal`, `estacion_objetivo`, `estaciones_caudal_entrada` y `estaciones_lluvia_entrada`.
3. Reejecutar el pipeline secuencial (`parser_dga.py` -> `features.py` -> `train.py` -> `backtesting.py`).

## Equipo Formulador

Proyecto desarrollado en **Ingeniería de Ejecución en Computación e Informática — Universidad Católica del Maule (UCM)** (Módulo Integrador II, ECI-324):

- **M. Ignacia Acevedo**
- **Luis Felipe Bahamondes**
- **Joaquín Cárdenas**
- **León Martínez**
- **Francisco Palma**