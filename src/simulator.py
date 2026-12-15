import json
import math
import re
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import pandas as pd
import pydeck as pdk
import streamlit as st

from src.explainability import ExplicadorAlertaRioClaro
from src.inference import MotorAlertaRioClaro

st.set_page_config(
    page_title="SAT Hidrológico Río Claro — Simulador Satelital + XAI",
    page_icon="🌊",
    layout="wide",
)

RUTA_EJE_GEO = Path("config/rio_claro_eje.json")


@st.cache_resource
def cargar_motores():
    motor = MotorAlertaRioClaro(models_dir="models")
    explicador = ExplicadorAlertaRioClaro(models_dir="models", n_centroides_fondo=35)
    return motor, explicador


@st.cache_data
def cargar_datos():
    df = pd.read_parquet("data/processed/dataset_features.parquet")
    df.index = pd.to_datetime(df.index)
    return df


def cargar_eje_rio() -> list[list[float]]:
    if RUTA_EJE_GEO.exists():
        with open(RUTA_EJE_GEO, "r", encoding="utf-8") as f:
            return json.load(f)
    return [
        [-71.6295, -35.3880],
        [-71.6465, -35.3940],
        [-71.6585, -35.3892],
        [-71.6735, -35.4042],
        [-71.6828, -35.4205],
        [-71.6898, -35.4308],
        [-71.6918, -35.4342],
    ]


def aplicar_perturbacion_escenario(
    df_ventana: pd.DataFrame,
    cols_X: list[str],
    delta_pp_mm: float,
    delta_pp_suelo_15d: float,
    delta_q_camarico: float,
    delta_q_lircay: float,
    delta_q_rauquen: float,
) -> pd.DataFrame:
    df_sim = df_ventana.copy()
    idx_t0 = df_sim.index[-1]

    q_rauquen_base = float(df_ventana.loc[idx_t0, "Q_07379002_t0"])
    dq_rauquen_base = float(df_ventana.loc[idx_t0, "Q_07379002_dQ_1d"])

    for col in cols_X:
        val_actual = float(df_sim.loc[idx_t0, col])

        if col.startswith("PP_"):
            if col.endswith("_t0"):
                df_sim.loc[idx_t0, col] = max(0.0, val_actual + delta_pp_mm)
            elif m := re.search(r"_acum(\d+)d$", col):
                dias = int(m.group(1))
                aporte = delta_pp_mm + (delta_pp_suelo_15d if dias >= 15 else 0.0)
                df_sim.loc[idx_t0, col] = max(0.0, val_actual + aporte)
            elif m := re.search(r"_mean_(\d+)d$", col):
                dias = int(m.group(1))
                aporte = (delta_pp_mm + (delta_pp_suelo_15d if dias >= 15 else 0.0)) / dias
                df_sim.loc[idx_t0, col] = max(0.0, val_actual + aporte)

        elif col.startswith("Q_07372001_"):
            if col.endswith("_t0"):
                df_sim.loc[idx_t0, col] = max(0.0, val_actual + delta_q_camarico)
            elif "_dQ_" in col:
                df_sim.loc[idx_t0, col] = val_actual + delta_q_camarico
            elif m := re.search(r"_mean_(\d+)d$", col):
                dias = int(m.group(1))
                df_sim.loc[idx_t0, col] = max(0.0, val_actual + (delta_q_camarico / dias))

        elif col.startswith("Q_07374001_"):
            if col.endswith("_t0"):
                df_sim.loc[idx_t0, col] = max(0.0, val_actual + delta_q_lircay)
            elif "_dQ_" in col:
                df_sim.loc[idx_t0, col] = val_actual + delta_q_lircay
            elif m := re.search(r"_mean_(\d+)d$", col):
                dias = int(m.group(1))
                df_sim.loc[idx_t0, col] = max(0.0, val_actual + (delta_q_lircay / dias))

        elif col.startswith("Q_07379002_"):
            if col.endswith("_t0"):
                df_sim.loc[idx_t0, col] = max(0.0, val_actual + delta_q_rauquen)
            elif "_dQ_" in col:
                df_sim.loc[idx_t0, col] = val_actual + delta_q_rauquen
            elif m := re.search(r"_mean_(\d+)d$", col):
                dias = int(m.group(1))
                df_sim.loc[idx_t0, col] = max(0.0, val_actual + (delta_q_rauquen / dias))

    df_sim.loc[idx_t0, "Q_07379002_t0"] = max(0.0, q_rauquen_base + delta_q_rauquen)
    df_sim.loc[idx_t0, "Q_07379002_dQ_1d"] = dq_rauquen_base + delta_q_rauquen
    return df_sim


def color_alerta(nivel: str) -> str:
    return {"VERDE": "#1b8a5a", "AMARILLO": "#e09f1f", "ROJO": "#c92a2a"}.get(nivel, "#555555")


def _suavizar_poligono(puntos: list[list[float]], iteraciones: int = 2) -> list[list[float]]:
    pts = puntos[:-1] if puntos[0] == puntos[-1] else list(puntos)
    for _ in range(iteraciones):
        nuevos = []
        n = len(pts)
        for i in range(n):
            p0 = pts[i]
            p1 = pts[(i + 1) % n]
            nuevos.append([0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]])
            nuevos.append([0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]])
        pts = nuevos
    return pts + [pts[0]]


def desplazar_eje(eje: list[list[float]], offset_este_m: float, offset_norte_m: float) -> list[list[float]]:
    """Desplaza el eje del río en metros para calibración visual exacta."""
    cos_lat = math.cos(math.radians(-35.415))
    dlon = offset_este_m / (111320.0 * cos_lat)
    dlat = offset_norte_m / 110540.0
    return [[round(lon + dlon, 6), round(lat + dlat, 6)] for lon, lat in eje]


def calcular_geometria_hidraulica(
    caudal_m3s: float,
    umbral_amarillo: float,
    umbral_rojo: float,
    eje_rio: list[list[float]],
) -> dict:
    q = max(5.0, float(caudal_m3s))
    altura_m = round(0.32 * (q ** 0.39), 2)

    ancho_medio_m = 13.0 * (q ** 0.27)
    if q > umbral_amarillo:
        ancho_medio_m += 0.14 * (q - umbral_amarillo)
    if q > 420.0:
        ancho_medio_m += 0.38 * (q - 420.0)

    if q >= umbral_rojo:
        nivel = "ROJO"
        fill_rgba = [220, 38, 38, 175]
        line_rgba = [254, 202, 202, 240]
    elif q >= umbral_amarillo:
        nivel = "AMARILLO"
        fill_rgba = [245, 158, 11, 165]
        line_rgba = [254, 243, 199, 230]
    else:
        nivel = "VERDE"
        fill_rgba = [14, 165, 233, 180]
        line_rgba = [186, 230, 253, 235]

    borde_este = []
    borde_oeste = []
    n_pts = len(eje_rio)

    for i, (lon, lat) in enumerate(eje_rio):
        p_prev = eje_rio[max(0, i - 1)]
        p_next = eje_rio[min(n_pts - 1, i + 1)]

        cos_lat = math.cos(math.radians(lat))
        dx_m = (p_next[0] - p_prev[0]) * 111320.0 * cos_lat
        dy_m = (p_next[1] - p_prev[1]) * 110540.0
        norm = math.hypot(dx_m, dy_m) or 1.0

        nx = -dy_m / norm
        ny = dx_m / norm

        en_llanura_parque = -35.436 <= lat <= -35.415
        factor_local = 1.45 if (en_llanura_parque and q > umbral_amarillo) else 1.05
        proporcion_este = 0.68 if (en_llanura_parque and q > 350.0) else 0.50

        half_este = (ancho_medio_m * proporcion_este) * factor_local
        half_oeste = (ancho_medio_m * (1.0 - proporcion_este)) * factor_local

        borde_este.append(
            [lon + (nx * half_este) / (111320.0 * cos_lat), lat + (ny * half_este) / 110540.0]
        )
        borde_oeste.append(
            [lon - (nx * half_oeste) / (111320.0 * cos_lat), lat - (ny * half_oeste) / 110540.0]
        )

    poligono_crudo = borde_este + list(reversed(borde_oeste)) + [borde_este[0]]
    poligono_suave = _suavizar_poligono(poligono_crudo, iteraciones=2)

    return {
        "nivel": nivel,
        "caudal_m3s": round(q, 2),
        "altura_estimada_m": altura_m,
        "ancho_espejo_m": round(ancho_medio_m * 1.45, 1),
        "poligono": poligono_suave,
        "fill_rgba": fill_rgba,
        "line_rgba": line_rgba,
        "elevacion_3d": round(altura_m * 3.0, 1),
    }


def crear_mapa_satelital_deck(
    geom_agua: dict,
    eje_rio: list[list[float]],
    usar_satelite: bool = True,
    vista_3d: bool = False,
    enfoque: str = "Tramo Completo (12,5 km)",
) -> pdk.Deck:
    capas = []

    if usar_satelite:
        capas.append(
            pdk.Layer(
                "TileLayer",
                id="esri-world-imagery",
                data="https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                min_zoom=0,
                max_zoom=19,
                tile_size=256,
                pickable=False,
            )
        )

    capas.append(
        pdk.Layer(
            "PolygonLayer",
            id="lamina-agua-rio-claro",
            data=[
                {
                    "nombre": (
                        f"Río Claro — Nivel {geom_agua['nivel']} | "
                        f"Caudal: {geom_agua['caudal_m3s']} m³/s | "
                        f"Altura est.: {geom_agua['altura_estimada_m']} m"
                    ),
                    "polygon": geom_agua["poligono"],
                    "color": geom_agua["fill_rgba"],
                    "line_color": geom_agua["line_rgba"],
                    "elevation": geom_agua["elevacion_3d"] if vista_3d else 0,
                }
            ],
            get_polygon="polygon",
            get_fill_color="color",
            get_line_color="line_color",
            get_elevation="elevation",
            extruded=vista_3d,
            wireframe=vista_3d,
            line_width_min_pixels=2,
            pickable=True,
        )
    )

    indices_hitos = [
        (0, "Estación DGA 07379002 (Rauquén)"),
        (1, "Puente Río Claro (Ruta 5 Sur)"),
        (9, "Sector Islas Buena Vista"),
        (13, "Balneario y Parque Río Claro"),
        (16, "Puente Camino a Pencahue"),
        (17, "Confluencia Estero Piduco"),
    ]
    puntos_criticos = pd.DataFrame(
        [
            {"nombre": nombre, "lon": eje_rio[idx][0], "lat": eje_rio[idx][1]}
            for idx, nombre in indices_hitos
            if idx < len(eje_rio)
        ]
    )

    capas.append(
        pdk.Layer(
            "ScatterplotLayer",
            id="hitos-hidrologicos",
            data=puntos_criticos,
            get_position="[lon, lat]",
            get_fill_color=[255, 255, 255, 245],
            get_line_color=[15, 23, 42, 255],
            line_width_min_pixels=2,
            get_radius=75,
            pickable=True,
        )
    )

    vistas = {
        "Tramo Completo (12,5 km)": (-35.4140, -71.6710, 12.3),
        "Foco Parque Río Claro y Piduco": (-35.4240, -71.6850, 13.8),
        "Foco Norte: Rauquén y Ruta 5": (-35.3910, -71.6480, 13.6),
    }
    lat_c, lon_c, zoom_c = vistas.get(enfoque, (-35.4140, -71.6710, 12.3))

    vista = pdk.ViewState(
        latitude=lat_c,
        longitude=lon_c,
        zoom=zoom_c,
        pitch=35 if vista_3d else 0,
        bearing=0,
    )

    return pdk.Deck(
        layers=capas,
        initial_view_state=vista,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={"text": "{nombre}"},
    )


def graficar_shap_streamlit(explicacion: dict, top_n: int = 8):
    df_det = pd.DataFrame(explicacion["detalle_completo"]).head(top_n).iloc[::-1]
    colores = ["#d62828" if v >= 0 else "#1d3557" for v in df_det["impacto_m3s"]]

    fig, ax = plt.subplots(figsize=(9, 4.3))
    bars = ax.barh(df_det["descripcion"], df_det["impacto_m3s"], color=colores)
    ax.axvline(0, color="black", linewidth=0.9)

    for bar, val in zip(bars, df_det["impacto_m3s"]):
        offset = 2.5 if val >= 0 else -2.5
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.1f} m³/s",
            va="center",
            ha=ha,
            fontsize=8.5,
        )

    ax.set_title(
        f"Descomposición SHAP ({explicacion['modelo_explicado']}) — "
        f"Base: {explicacion['caudal_base_esperado_m3s']} m³/s → "
        f"Pronóstico: {explicacion['caudal_pronosticado_t1_m3s']} m³/s"
    )
    ax.set_xlabel("Aporte individual al caudal pronosticado (m³/s)")
    ax.margins(x=0.22)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    return fig


def main():
    motor, explicador = cargar_motores()
    df_feat = cargar_datos()

    metricas = motor.metadata.get("metricas_ganador", {})
    nse_val = metricas.get("NSE", 0.9373)
    rmse_val = next((v for k, v in metricas.items() if "rmse" in k.lower()), 22.841)

    st.title("🌊 Simulador Satelital SAT + Explicabilidad (XAI) — Río Claro")
    st.caption(
        f"Prototipo UCM (Módulo Integrador II) | Modelo activo: **{motor.metadata['modelo_ganador']}** "
        f"(NSE = {nse_val} | RMSE = {rmse_val} m³/s)"
    )

    # --- Barra lateral: Selección de fecha base ---
    st.sidebar.header("1. Ventana Histórica Base (7 días)")
    eventos_ref = {
        "Día normal de estiaje (2026-01-15)": "2026-01-15",
        "Pre-alerta invernal (2026-07-24)": "2026-07-24",
        "Crecida crítica Nivel Rojo (2026-07-31)": "2026-07-31",
        "Crecida histórica (2020-06-27)": "2020-06-27",
        "Elegir fecha manual": None,
    }
    sel_evento = st.sidebar.selectbox("Evento de referencia:", list(eventos_ref.keys()))

    fechas_validas = df_feat.index[6:]
    if eventos_ref[sel_evento] and pd.Timestamp(eventos_ref[sel_evento]) in fechas_validas:
        fecha_sel = pd.Timestamp(eventos_ref[sel_evento])
    else:
        fecha_in = st.sidebar.date_input(
            "Fecha de observación (t0):",
            value=fechas_validas[-1].date(),
            min_value=fechas_validas[0].date(),
            max_value=fechas_validas[-1].date(),
        )
        fecha_sel = fechas_validas[fechas_validas <= pd.Timestamp(fecha_in)][-1]

    pos = df_feat.index.get_loc(fecha_sel)
    df_ventana_base = df_feat.iloc[pos - 6 : pos + 1]

    # --- Escenarios Hidrológicos Acoplados ---
    st.sidebar.divider()
    st.sidebar.header("2. Escenario Hidrológico 'What-If'")
    perfiles = {
        "Sin perturbación (Datos reales)": (0.0, 0.0, 0.0, 0.0, 0.0),
        "Tormenta moderada (Suelo seco)": (35.0, 0.0, 45.0, 50.0, 30.0),
        "Río Atmosférico (Suelo saturado + crecida)": (65.0, 140.0, 120.0, 140.0, 90.0),
        "Cresta súbita tributario Lircay + Camarico": (20.0, 40.0, 180.0, 210.0, 110.0),
    }
    perfil_sel = st.sidebar.selectbox("Preset físicamente acoplado:", list(perfiles.keys()))
    def_pp, def_suelo, def_cam, def_lir, def_rau = perfiles[perfil_sel]

    with st.sidebar.expander("Ajuste fino de variables en t0", expanded=True):
        delta_pp = st.slider("🌧️ Lluvia hoy en cuenca (+mm):", -20.0, 120.0, def_pp, step=5.0)
        delta_suelo = st.slider("💧 Saturación acumulada 15d (+mm):", 0.0, 250.0, def_suelo, step=10.0)
        delta_cam = st.slider("🏔️ Caudal Camarico aguas arriba (+m³/s):", -30.0, 350.0, def_cam, step=10.0)
        delta_lir = st.slider("🏞️ Caudal tributario Lircay (+m³/s):", -30.0, 350.0, def_lir, step=10.0)
        delta_rau = st.slider("📍 Caudal actual Rauquén (+m³/s):", -30.0, 250.0, def_rau, step=10.0)

    # --- Ejecución de Inferencia ---
    res_base = motor.predecir_desde_ventana(df_ventana_base)
    df_ventana_sim = aplicar_perturbacion_escenario(
        df_ventana_base,
        motor.cols_X,
        delta_pp,
        delta_suelo,
        delta_cam,
        delta_lir,
        delta_rau,
    )
    res_sim = motor.predecir_desde_ventana(df_ventana_sim)

    q_base_t0 = float(res_base["hidrologia_m3s"]["caudal_observado_t0"])
    q_sim_t1 = float(res_sim["hidrologia_m3s"]["caudal_pronosticado_t1"])
    u_amarillo = float(motor.umbrales["nivel_amarillo_P85"])
    u_rojo = float(motor.umbrales["nivel_rojo_desborde_P99"])

    # --- Tarjetas de Comparación ---
    col1, col2 = st.columns(2)
    with col1:
        nb = res_base["alerta"]["nivel"]
        st.subheader(f"Escenario Base Real ({res_base['fecha_base_observacion']})")
        st.markdown(
            f"<div style='padding:12px;border-radius:8px;background:{color_alerta(nb)};color:white;'>"
            f"<b>NIVEL {nb}</b> — {res_base['alerta']['criterio_activacion']}</div>",
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2)
        b1.metric("Caudal Hoy (t0)", f"{q_base_t0} m³/s")
        b2.metric("Pronóstico LSTM (t+1d)", f"{res_base['hidrologia_m3s']['caudal_pronosticado_t1']} m³/s")

    with col2:
        ns = res_sim["alerta"]["nivel"]
        diff = q_sim_t1 - float(res_base["hidrologia_m3s"]["caudal_pronosticado_t1"])
        st.subheader("Escenario Simulado con IA")
        st.markdown(
            f"<div style='padding:12px;border-radius:8px;background:{color_alerta(ns)};color:white;'>"
            f"<b>NIVEL {ns}</b> — {res_sim['alerta']['criterio_activacion']}</div>",
            unsafe_allow_html=True,
        )
        s1, s2 = st.columns(2)
        s1.metric("Caudal Simulado (t0)", f"{res_sim['hidrologia_m3s']['caudal_observado_t0']} m³/s")
        s2.metric(
            "Pronóstico LSTM Simulado (t+1d)",
            f"{q_sim_t1} m³/s",
            delta=f"{diff:+.2f} m³/s",
            delta_color="inverse",
        )

    # --- Módulo Satelital Interactivo con Animación y Calibración ---
    st.divider()
    col_sat_hdr, col_sat_opts, col_sat_btn = st.columns([1.8, 1.5, 0.9])
    with col_sat_hdr:
        st.subheader("🛰️ Simulación Satelital de Expansión de Cauce — Río Claro (Talca)")
        st.caption(
            "Visualización georreferenciada sobre imagen satelital Esri World Imagery (Rauquén → Parque Río Claro → Piduco)."
        )
    with col_sat_opts:
        c_op1, c_op2 = st.columns(2)
        capa_base = c_op1.radio("Mapa base:", ["Satélite Real", "Mapa Urbano"], horizontal=True)
        vista_3d = c_op1.checkbox("Relieve 3D del agua", value=False)
        enfoque_mapa = c_op2.selectbox(
            "Sector de enfoque:",
            [
                "Tramo Completo (12,5 km)",
                "Foco Parque Río Claro y Piduco",
                "Foco Norte: Rauquén y Ruta 5",
            ],
        )
    with col_sat_btn:
        st.write("")
        animar = st.button("▶ Animar Crecida", width="stretch")

    with st.expander("🛠️ Calibración fina del trazado sobre el mapa (opcional)", expanded=False):
        c_cal1, c_cal2, c_cal3 = st.columns([1.2, 1.2, 0.8])
        off_este = c_cal1.slider("Ajuste Este / Oeste (metros):", -800, 800, 0, step=20)
        off_norte = c_cal2.slider("Ajuste Norte / Sur (metros):", -800, 800, 0, step=20)
        eje_base = cargar_eje_rio()
        eje_calibrado = desplazar_eje(eje_base, off_este, off_norte)
        if c_cal3.button("💾 Guardar posición", width="stretch"):
            RUTA_EJE_GEO.parent.mkdir(parents=True, exist_ok=True)
            with open(RUTA_EJE_GEO, "w", encoding="utf-8") as f:
                json.dump(eje_calibrado, f, indent=2)
            st.success("Trazado guardado en config/rio_claro_eje.json")

    usar_satelite = capa_base == "Satélite Real"
    placeholder_mapa = st.empty()

    if animar:
        q_inicio = min(q_base_t0, q_sim_t1 * 0.25) if q_sim_t1 > q_base_t0 else q_base_t0
        pasos = 12
        for paso in range(pasos + 1):
            frac = paso / pasos
            q_interp = q_inicio + frac * (q_sim_t1 - q_inicio)
            geom_step = calcular_geometria_hidraulica(q_interp, u_amarillo, u_rojo, eje_calibrado)
            with placeholder_mapa.container():
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Progreso Simulación", f"{int(frac * 100)}%")
                k2.metric("Caudal Instantáneo", f"{geom_step['caudal_m3s']} m³/s")
                k3.metric("Altura Lámina Est.", f"{geom_step['altura_estimada_m']} m")
                k4.metric("Estado Semáforo", f"NIVEL {geom_step['nivel']}")
                st.pydeck_chart(
                    crear_mapa_satelital_deck(
                        geom_step, eje_calibrado, usar_satelite, vista_3d, enfoque_mapa
                    ),
                    width="stretch",
                )
            time.sleep(0.28)
    else:
        geom_actual = calcular_geometria_hidraulica(q_sim_t1, u_amarillo, u_rojo, eje_calibrado)
        with placeholder_mapa.container():
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Caudal Proyectado (t+1d)", f"{geom_actual['caudal_m3s']} m³/s")
            k2.metric("Altura Lámina Estimada", f"{geom_actual['altura_estimada_m']} m")
            k3.metric("Ancho Espejo Est. (Parque)", f"{geom_actual['ancho_espejo_m']} m")
            k4.metric("Estado Semáforo", f"NIVEL {geom_actual['nivel']}")
            st.pydeck_chart(
                crear_mapa_satelital_deck(
                    geom_actual, eje_calibrado, usar_satelite, vista_3d, enfoque_mapa
                ),
                width="stretch",
            )

    # --- Gráfico de Hidrograma + Explicabilidad SHAP ---
    st.divider()
    col_izq, col_der = st.columns([1.05, 1.0])

    with col_izq:
        st.subheader("Trayectoria de Caudal (7 días + 24h)")
        fechas_hist = list(df_ventana_base.index)
        fecha_fut = fechas_hist[-1] + pd.Timedelta(days=1)
        q_base = list(df_ventana_base["Q_07379002_t0"].values)
        q_sim = list(df_ventana_sim["Q_07379002_t0"].values)

        fig_h, ax = plt.subplots(figsize=(8.5, 4.3))
        ax.plot(fechas_hist, q_base, marker="o", color="#2b2d42", label="Observado 7d (Base)")
        ax.plot(
            [fechas_hist[-1], fecha_fut],
            [q_base[-1], res_base["hidrologia_m3s"]["caudal_pronosticado_t1"]],
            "--s",
            color="#1d3557",
            label="Pronóstico Base (t+1d)",
        )
        ax.plot(
            [fechas_hist[-1], fecha_fut],
            [q_sim[-1], q_sim_t1],
            "--^",
            linewidth=2.2,
            color="#d62828",
            label="Pronóstico Simulado (t+1d)",
        )
        ax.axhline(u_rojo, color="red", linestyle="-.", label=f"Nivel Rojo ({u_rojo} m³/s)")
        ax.axhline(u_amarillo, color="orange", linestyle=":", label=f"Nivel Amarillo ({u_amarillo} m³/s)")
        ax.set_ylabel("Caudal Rauquén (m³/s)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_h)

    with col_der:
        st.subheader("¿Por qué la IA emite esta alerta? (SHAP)")
        modo_xai = st.radio(
            "Motor de atribución:",
            ["LSTM (Exacto al modelo ganador, ~2s)", "XGBoost (Instantáneo TreeSHAP)"],
            horizontal=True,
        )
        if modo_xai.startswith("LSTM"):
            with st.spinner("Calculando valores Shapley sobre red LSTM..."):
                exp = explicador.explicar_ventana_lstm(df_ventana_sim, nsamples=120)
        else:
            exp = explicador.explicar_ventana_xgb(df_ventana_sim)

        st.pyplot(graficar_shap_streamlit(exp, top_n=8))

    with st.expander("Inspeccionar carga útil JSON de salida (OE4) y factores SHAP"):
        c_j1, c_j2 = st.columns(2)
        c_j1.json(res_sim)
        c_j2.dataframe(pd.DataFrame(exp["top_impulsores_alza"]), width="stretch")

    st.info(res_sim["disclaimer_institucional"])


if __name__ == "__main__":
    main()