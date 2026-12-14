from pathlib import Path
import yaml, unicodedata
import numpy as np
import pandas as pd

MAPA_VARIABLES = {
    "caudal": ("Caudal_diario", "Q_m3s"),
    "precipitacion": ("Precipitacion_diaria", "PP_mm"),
    "temp_media": ("TEMP_MEDIA_DIARIA", "Tmed_C"),
    "tmax": ("TMAX", "Tmax_C"),
    "tmin": ("TMIN", "Tmin_C"),
}

def cargar_config(ruta_yaml: str = "config/params.yaml") -> dict:
    with open(ruta_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def quitar_tildes(texto: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )

def leer_txt_dga(ruta_archivo: Path) -> pd.DataFrame:
    """Lee un .txt de reportes históricos MOP/DGA probando UTF-8 y Latin-1."""
    for enc in ("utf-8-sig", "latin-1", "cp1252"):
        try:
            df = pd.read_csv(
                ruta_archivo,
                sep=",",
                encoding=enc,
                dtype={"CODIGO ESTACION": str},
                low_memory=False,
            )
            df.columns = [quitar_tildes(c.strip()) for c in df.columns]
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"No se pudo decodificar el archivo: {ruta_archivo}")

def filtrar_cuenca_rio_claro(df: pd.DataFrame, cfg_cuenca: dict) -> pd.DataFrame:
    """ Filtra estaciones del prefijo BNA 0737 o nombres vinculados con la subcuenca """
    cfg_cuenca = cfg_cuenca or {}
    prefijo = str(cfg_cuenca.get("prefijo_bna_principal", "0737"))
    keywords = cfg_cuenca.get(
        "palabras_clave_nombre",
        ["CLARO", "LIRCAY", "TALCA", "CAMARICO", "RAUQUEN", "VILCHES", "PANGUE", "PELARCO", "SAN CLEMENTE"],
    )
    patron_nombre = "|".join(keywords)

    df["CODIGO ESTACION"] = df["CODIGO ESTACION"].str.strip()
    df["NOMBRE ESTACION"] = df["NOMBRE ESTACION"].str.strip()

    cond_bna = df["CODIGO ESTACION"].str.startswith(prefijo, na=False)
    cond_nombre = df["NOMBRE ESTACION"].str.contains(patron_nombre, case=False, na=False)

    return df[cond_bna | cond_nombre].copy()

def limpiar_valores_imposibles(serie: pd.Series, var_std: str) -> tuple[pd.Series, int]:
    """ Reemplaza por NaN valores fisicamente imposibles segun variable """
    s = pd.to_numeric(serie, errors="coerce")
    if var_std in ("Q_m3s", "PP_mm"):
        invalido = (s < 0) | (s > 10000)
    else:
        invalido = (s < -30) | (s > 50)
    n_invalidos = int(invalido.sum())
    s[invalido] = np.nan
    return s, n_invalidos

def calcular_max_brecha_dias(serie: pd.Series) -> int:
    """ Calcula la maxima cantidad de dias consecutivos faltantes (NaN) """
    es_nulo = serie.isna()
    if not es_nulo.any():
        return 0
    grupos = (~es_nulo).cumsum()
    return int(es_nulo.groupby(grupos).sum().max())

def auditar_y_consolidar(ruta_yaml: str = "config/params.yaml") -> pd.DataFrame:
    cfg = cargar_config(ruta_yaml)
    raw_dir = Path(cfg["datos"]["ruta_raw"])
    interim_dir = Path(cfg["datos"]["ruta_interim"])
    reports_dir = Path(cfg["datos"]["ruta_reports"])

    interim_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    ev = cfg["auditoria"]["eventos_criticos_2023"]
    umbral_ok = cfg["auditoria"]["umbral_completitud_minimo"]

    filas_calidad = []
    tablas_procesadas = []

    for clave_var, nombre_archivo in cfg["datos"]["archivos"].items():
        ruta_txt = raw_dir / nombre_archivo
        if not ruta_txt.exists():
            print(f"[AVISO] No se encontró {ruta_txt}, se omite.")
            continue

        col_orig, col_std = MAPA_VARIABLES[clave_var]
        print(f"Procesando {nombre_archivo} ({col_std})...")

        df_raw = leer_txt_dga(ruta_txt)
        df_sub = filtrar_cuenca_rio_claro(df_raw, cfg["cuenca"])

        df_sub["FECHA"] = pd.to_datetime(df_sub["FECHA"], format="%d/%m/%Y", errors="coerce")
        df_sub = df_sub.dropna(subset=["FECHA"])

        # Eliminar duplicados exactos por estación y fecha
        duplicados = int(df_sub.duplicated(subset=["CODIGO ESTACION", "FECHA"]).sum())
        df_sub = df_sub.drop_duplicates(subset=["CODIGO ESTACION", "FECHA"], keep="first")

        df_sub[col_std], n_imposibles = limpiar_valores_imposibles(df_sub[col_orig], col_std)

        # Auditoría estación por estación
        for (cod, nombre, comuna, alt), grp in df_sub.groupby(
            ["CODIGO ESTACION", "NOMBRE ESTACION", "COMUNA", "ALTITUD"], dropna=False
        ):
            grp = grp.sort_values("FECHA").set_index("FECHA")
            f_ini, f_fin = grp.index.min(), grp.index.max()
            rango_completo = pd.date_range(f_ini, f_fin, freq="D")
            s_continua = grp[col_std].reindex(rango_completo)

            total_dias = len(rango_completo)
            validos = int(s_continua.notna().sum())
            completitud_total = round((validos / total_dias) * 100, 2) if total_dias > 0 else 0.0
            max_brecha = calcular_max_brecha_dias(s_continua)

            # Completitud específica en temporales de junio y agosto 2023
            s_jun23 = s_continua.loc[ev["junio_inicio"] : ev["junio_fin"]]
            s_ago23 = s_continua.loc[ev["agosto_inicio"] : ev["agosto_fin"]]

            comp_jun23 = round(s_jun23.notna().mean() * 100, 1) if len(s_jun23) > 0 else 0.0
            comp_ago23 = round(s_ago23.notna().mean() * 100, 1) if len(s_ago23) > 0 else 0.0

            cumple_criterio = (comp_jun23 >= umbral_ok) and (comp_ago23 >= umbral_ok)

            filas_calidad.append(
                {
                    "codigo_bna": cod,
                    "estacion": nombre,
                    "comuna": str(comuna).strip(),
                    "altitud_msnm": alt,
                    "variable": col_std,
                    "fecha_inicio": f_ini.strftime("%Y-%m-%d"),
                    "fecha_fin": f_fin.strftime("%Y-%m-%d"),
                    "dias_esperados": total_dias,
                    "completitud_total_pct": completitud_total,
                    "max_brecha_dias": max_brecha,
                    "duplicados_eliminados": duplicados,
                    "valores_imposibles": n_imposibles,
                    "completitud_jun2023_pct": comp_jun23,
                    "completitud_ago2023_pct": comp_ago23,
                    "aprobada_oe1": cumple_criterio,
                }
            )

            # Guardar serie reindexada continua para consolidación
            df_est = pd.DataFrame(
                {
                    "FECHA": rango_completo,
                    "codigo_bna": cod,
                    "estacion": nombre,
                    "variable": col_std,
                    "valor": s_continua.values,
                }
            )
            tablas_procesadas.append(df_est)

    matriz_calidad = pd.DataFrame(filas_calidad).sort_values(
        by=["variable", "aprobada_oe1", "completitud_ago2023_pct"],
        ascending=[True, False, False],
    )
    ruta_matriz = reports_dir / "matriz_calidad.csv"
    matriz_calidad.to_csv(ruta_matriz, index=False, encoding="utf-8-sig")

    df_consolidado = pd.concat(tablas_procesadas, ignore_index=True)
    ruta_parquet = interim_dir / "series_rio_claro_auditadas.parquet"
    df_consolidado.to_parquet(ruta_parquet, index=False)

    print(f"\n[OK] Matriz de Calidad guardada en: {ruta_matriz}")
    print(f"[OK] Dataset consolidado guardado en: {ruta_parquet}")
    return matriz_calidad

if __name__ == "__main__":
    matriz = auditar_y_consolidar()
    print("\n--- RESUMEN MATRIZ DE CALIDAD (ESTACIONES CANDIDATAS) ---")
    print(
        matriz[
            [
                "codigo_bna",
                "estacion",
                "variable",
                "fecha_inicio",
                "fecha_fin",
                "completitud_total_pct",
                "completitud_jun2023_pct",
                "completitud_ago2023_pct",
                "aprobada_oe1",
            ]
        ].to_string(index=False)
    )