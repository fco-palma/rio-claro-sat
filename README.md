# Sistema Predictivo Basado en IA para Anticipación de Crecidas — Río Claro (Talca)

Prototipo de **Sistema de Alerta Temprana (SAT)** hidrológico desarrollado en la carrera de **Ingeniería de Ejecución en Computación e Informática (Universidad Católica del Maule)**, orientado a pronosticar el caudal diario a 24 horas ($\hat{Q}(t+1\text{ día})$), detectar eventos críticos de crecida en el tramo urbano del Río Claro, Talca (estación objetivo DGA **`07379002` — Río Claro en Rauquén**) y auditar visualmente cada alerta mediante explicabilidad **SHAP** y simulación geoespacial.

> **AVISO INSTITUCIONAL:** Este software constituye una herramienta experimental de apoyo analítico desarrollada con fines académicos y **no reemplaza** bajo ninguna circunstancia los avisos, alertas ni protocolos oficiales emitidos por **SENAPRED**, la **Dirección General de Aguas (DGA)** ni la **Ilustre Municipalidad de Talca**.

---

## Arquitectura del Sistema

### 1. Pipeline Hidrológico y Predictivo (OE1 – OE5)

El núcleo analítico implementa un flujo reproducible en cinco etapas desacopladas mediante parámetros centralizados en `config/params.yaml`:

1. **Auditoría Hidrometeorológica (`src/parser_dga.py` — OE1):** Consolidación de series históricas oficiales DGA (1999–2026) de caudal, precipitación y temperatura para la subcuenca del Río Claro (prefijo BNA `0737`), control de completitud, detección de brechas instrumentales e imputación lineal acotada ($\le 3$ días).
2. **Ingeniería de Características y EDA (`src/features.py` — OE2):** Pruebas de estacionariedad Dickey-Fuller Aumentado (`ADF`), análisis de correlación cruzada lluvia-caudal (`CCF`, confirmando desfase físico óptimo en `lag_1d` con $r = 0,7126$), generación de 59 variables predictoras (rezagos, tasas de ascenso $\Delta Q$ y ventanas móviles) y partición cronológica estricta 80/20 (`2017-02-16`) sin *data leakage*.
3. **Modelamiento Predictivo (`src/train.py` — OE3):** Entrenamiento y comparación sobre ventanas continuas de 7 días de una red neuronal recurrente **LSTM**, **XGBoost**, **Random Forest**, **Regresión Ridge** y **Persistencia** como línea base hidrológica.
4. **Motor de Alertas JSON (`src/inference.py` — OE4):** Clasificación automatizada tipo semáforo (**Verde**, **Amarillo**, **Rojo**) calibrada mediante curvas *Precision-Recall* sobre el conjunto de entrenamiento, con salida estructurada en JSON y validación mediante pruebas unitarias (`pytest`).
5. **Validación Retrospectiva (`src/backtesting.py` — OE5):** Auditoría fuera de muestra (*out-of-sample* 2017–2026) mediante matriz de confusión sobre eventos reales de desborde e hidrogramas comparativos.

### 2. Módulos Interactivos de Soporte a Decisiones (v1.1)

6. **Explicabilidad Hidrológica XAI (`src/explainability.py`):** Descomposición aditiva de cada pronóstico mediante valores **SHAP** en unidades físicas reales ($\text{m}^3/\text{s}$) directamente sobre el modelo ganador **LSTM** (`KernelExplainer`) y auditoría global sobre **XGBoost** (`TreeExplainer`), traduciendo las 59 variables técnicas a etiquetas hidrológicas comprensibles para gestión de emergencias.
7. **Simulador Satelital "What-If" (`src/simulator.py`):** Interfaz web interactiva desarrollada en **Streamlit + PyDeck** que permite inyectar escenarios hidrometeorológicos acoplados (lluvia aguda, saturación de suelo a 15 días y crecidas en Camarico/Lircay), animar la expansión paramétrica del espejo de agua sobre imágenes satelitales reales de Talca (`config/rio_claro_eje.json`) e inspeccionar en vivo los impulsores SHAP de cada cambio de alerta.

---

## Resultados Principales (Validación Out-of-Sample 2017–2026)

Evaluación sobre **1.278 días** independientes fuera de muestra (incluyendo crecidas extremas superiores a $1.000\text{ m}^3/\text{s}$):

| Modelo | NSE | RMSE (m³/s) | MAE (m³/s) | $R^2$ | Sensibilidad Nivel Rojo | Precisión Nivel Rojo | Puntaje F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM (Seleccionado)** | **0.9373** | **22.841** | 10.238 | **0.9373** | **72.73%** | 72.73% | **0.7273** |
| XGBoost | 0.9320 | 23.780 | 7.530 | 0.9320 | 72.73% | 88.89% | 0.8000 |
| Random Forest | 0.9292 | 24.261 | 6.543 | 0.9292 | 54.55% | 85.71% | 0.6667 |
| Regresión Ridge | 0.8236 | 38.304 | 16.983 | 0.8236 | 54.55% | 85.71% | 0.6667 |
| Persistencia (Baseline) | 0.5595 | 60.528 | 13.487 | 0.5595 | 36.36% | 36.36% | 0.3636 |

- **Reducción de error continuo:** La arquitectura **LSTM** alcanza una eficiencia de Nash-Sutcliffe de **`0.9373`** y reduce el `RMSE` en un **62,3%** respecto a la línea base de persistencia (`60,528 m³/s` $\rightarrow$ `22,841 m³/s`).
- **Detección de crecidas críticas:** En *backtesting* histórico, el modelo duplica la sensibilidad del monitoreo reactivo (`72,73%` frente a `36,36%` de persistencia) y cumple ambas metas de diseño del proyecto ($\text{Sensibilidad} \ge 70\%$ y $F1 \ge 0,60$).
- **Consistencia física verificada con SHAP:** En la crecida crítica del `2026-07-31` ($\hat{Q} = 581,72\text{ m}^3/\text{s}$, Nivel Rojo), el modelo atribuye el ascenso principalmente a la precipitación diaria de cuenca (`+84,71 m³/s`), el acumulado de tormenta de 3 días (`+67,73 m³/s`), el aporte del tributario Río Lircay (`+58,66 m³/s`) y la saturación previa del suelo a 15 días (`+36,08 m³/s`).

---

## Umbrales Operativos del Semáforo de Alerta (OE4)

Calibrados exclusivamente sobre la partición de entrenamiento (`1999–2017`) para evitar filtración de datos:

| Nivel de Alerta | Condición de Activación | Valor Calibrado |
| :--- | :--- | :--- |
| **VERDE** | Caudal pronosticado y tasa de ascenso dentro de régimen normal | $\hat{Q}(t+1) < 112,00\text{ m}^3/\text{s}$ y $\Delta Q < 60,00\text{ m}^3/\text{s/día}$ |
| **AMARILLO** | Supera percentil 85 histórico (`P85`) o tasa de ascenso rápido (`dQ P90`) | $\hat{Q}(t+1) \ge 112,00\text{ m}^3/\text{s}$ o $\Delta Q \ge 60,00\text{ m}^3/\text{s/día}$ |
| **ROJO** | Alcanza o supera el umbral preventivo calibrado (cota física de desborde `P99`: $596,35\text{ m}^3/\text{s}$) | $\hat{Q}(t+1) \ge 558,76\text{ m}^3/\text{s}$ |

---

## Instalación y Ejecución Rápida

El repositorio ya incluye las series históricas auditadas de la subcuenca en `data/interim/` y `data/processed/`, por lo que puedes entrenar, evaluar, auditar con SHAP y abrir el simulador satelital sin descargar archivos externos:

```bash
# 1. Crear y activar entorno virtual (recomendado Python 3.11 - 3.13)
python -m venv .venv
# En Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# En Linux / macOS:
# source .venv/bin/activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Generar matriz de variables (lags, ventanas móviles y CCF)
python src/features.py

# 4. Entrenar modelos y calibrar umbrales de alerta
python src/train.py

# 5. Ejecutar validación retrospectiva (backtesting Nivel Rojo e hidrograma)
python src/backtesting.py

# 6. Emitir pronóstico y alerta estructurada en JSON
python src/inference.py

# 7. Generar reportes y gráficos de explicabilidad SHAP (XAI)
python src/explainability.py

# 8. Ejecutar suite completa de pruebas unitarias (9 tests: inferencia + XAI)
python -m pytest -v

# 9. Lanzar simulador satelital interactivo en el navegador
streamlit run src/simulator.py
```

### Nota sobre los datos crudos de la DGA (`src/parser_dga.py`)

Los archivos `.txt` originales descargados desde la DGA abarcan toda la Región del Maule y superan el límite de 100 MB por archivo de GitHub (`caudal_diario_historico_7.txt` pesa 101,5 MB), por lo que no se incluyen sin comprimir en `data/raw/`. Si deseas ejecutar la etapa inicial de auditoría desde cero (`python src/parser_dga.py`), descarga los registros diarios históricos de caudal, precipitación y temperatura de la Región del Maule desde el portal oficial de la DGA y colócalos en `data/raw/` con los nombres definidos en `config/params.yaml`.

---

## Cuadernos Reproducibles (`notebooks/`)

El repositorio incluye tres cuadernos Jupyter listos para inspección visual y defensa técnica:

- `notebooks/01_auditoria_y_calidad.ipynb`: Inventario de estaciones BNA `0737`, porcentajes de completitud histórica y matriz de calidad (`OE1`).
- `notebooks/02_eda_y_feature_eng.ipynb`: Pruebas de estacionariedad `ADF`, gráficos de correlación cruzada lluvia-caudal (`CCF`) y resumen de particiones (`OE2`).
- `notebooks/03_backtesting_validacion.ipynb`: Matriz comparativa de modelos, métricas de clasificación en Nivel Rojo y emisión de alerta JSON en vivo (`OE3`–`OE5`).

---

## Estructura del Repositorio

```text
├── config/
│   ├── params.yaml                          # Parámetros de estaciones BNA, rezagos y partición
│   └── rio_claro_eje.json                   # Eje georreferenciado calibrado del Río Claro (Talca)
├── data/
│   ├── interim/                             # Series auditadas de la subcuenca Río Claro (.parquet)
│   ├── processed/                           # Datasets limpios y matriz de features (.csv / .parquet)
│   └── raw/                                 # Directorio destinado a archivos crudos DGA (.txt)
├── models/
│   ├── metadata_modelo.json                 # Métricas del modelo ganador y umbrales calibrados
│   ├── modelo_lstm.keras                    # Red neuronal LSTM entrenada y serializada
│   ├── modelo_rf.joblib                     # Modelo Random Forest serializado
│   ├── modelo_ridge.joblib                  # Modelo Regresión Ridge serializado
│   ├── modelo_xgb.joblib                    # Modelo XGBoost serializado
│   ├── scaler_X.joblib                      # Escalador MinMax de variables predictoras
│   └── scaler_y.joblib                      # Escalador MinMax de caudal objetivo
├── notebooks/
│   ├── 01_auditoria_y_calidad.ipynb
│   ├── 02_eda_y_feature_eng.ipynb
│   └── 03_backtesting_validacion.ipynb
├── reports/
│   ├── xai/                                 # Reportes y gráficos de explicabilidad SHAP (.csv / .png / .json)
│   ├── backtesting_clasificacion_nivel_rojo.csv
│   ├── comparacion_modelos_oe3.csv
│   ├── correlacion_cruzada_ccf.csv
│   ├── hidrograma_backtesting_julio2026.png
│   ├── matriz_calidad.csv
│   ├── predicciones_out_of_sample.parquet
│   └── pruebas_estacionariedad_adf.csv
├── src/
│   ├── __init__.py
│   ├── backtesting.py                       # Validación retrospectiva y generación de hidrogramas
│   ├── explainability.py                    # Motor de explicabilidad SHAP (LSTM + XGBoost)
│   ├── features.py                          # Ingeniería de características y análisis CCF/ADF
│   ├── fetch_rio_geo.py                     # Generador del eje georreferenciado del cauce
│   ├── inference.py                         # Motor de inferencia y salida JSON tipo semáforo
│   ├── models.py                            # Definiciones auxiliares de arquitecturas
│   ├── parser_dga.py                        # Parser y auditoría de archivos planos DGA
│   ├── simulator.py                         # Simulador satelital interactivo "What-If" + XAI (Streamlit)
│   └── train.py                             # Entrenamiento, validación y calibración de umbrales
├── tests/
│   ├── test_explainability.py               # Pruebas unitarias de consistencia aditiva SHAP
│   └── test_inference.py                    # Pruebas unitarias de umbrales e inferencia JSON
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Guía de Replicabilidad en Otras Cuencas

Para adaptar esta arquitectura a otra cuenca pluvial chilena:

1. Descargar las series históricas diarias de la DGA (caudal, precipitación y temperatura) en `data/raw/`.
2. Actualizar en `config/params.yaml` los campos `prefijo_bna_principal`, `estacion_objetivo`, `estaciones_caudal_entrada` y `estaciones_lluvia_entrada`.
3. Ejecutar secuencialmente `python src/parser_dga.py` $\rightarrow$ `python src/features.py` $\rightarrow$ `python src/train.py` $\rightarrow$ `python src/backtesting.py` $\rightarrow$ `python src/explainability.py`.

---

## Equipo Formulador

Proyecto desarrollado en **Ingeniería de Ejecución en Computación e Informática — Universidad Católica del Maule (UCM)** (Módulo Integrador II, ECI-324):

- **M. Ignacia Acevedo**
- **Luis Felipe Bahamondes**
- **Joaquín Cárdenas**
- **León Martínez**
- **Francisco Palma**