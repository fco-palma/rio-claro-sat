import json
from pathlib import Path


def generar_eje_rio_claro_calibrado(salida_json: str = "config/rio_claro_eje.json"):
    """
    Guarda el eje central georreferenciado del Río Claro en Talca (24 vértices)
    calibrado sobre el cauce real desde Rauquén hasta el sector sur de Culenar.
    """
    eje_calibrado = [
        [-71.6295, -35.3880],  # 0: Estación DGA 07379002 (Rauquén)
        [-71.6345, -35.3915],  # 1: Puente Río Claro (Ruta 5 Sur)
        [-71.6405, -35.3945],  # 2: Tramo Norte bajo Ruta 5
        [-71.6465, -35.3940],  # 3: Entrada curva norte Barrio Norte
        [-71.6525, -35.3905],  # 4: Curva meandro norte (ápice)
        [-71.6585, -35.3892],  # 5: Curva superior Parcelación Buena Vista
        [-71.6635, -35.3915],  # 6: Quiebre poniente hacia zona de islas
        [-71.6675, -35.3955],  # 7: Entrada Norte Islas Buena Vista
        [-71.6708, -35.3998],  # 8: Brazo principal Isla Buena Vista Norte
        [-71.6735, -35.4042],  # 9: Centro Islas Buena Vista
        [-71.6758, -35.4088],  # 10: Salida Sur Islas Buena Vista
        [-71.6778, -35.4132],  # 11: Sector Las Tinajas
        [-71.6802, -35.4172],  # 12: Acceso Norte Parque Río Claro
        [-71.6828, -35.4205],  # 13: Balneario Municipal (final Alameda)
        [-71.6852, -35.4240],  # 14: Parque Río Claro (llanura inundable este)
        [-71.6875, -35.4275],  # 15: Parque Río Claro Sur (frente a rotonda)
        [-71.6898, -35.4308],  # 16: Puente Camino a Pencahue (Ruta K-60)
        [-71.6918, -35.4342],  # 17: Confluencia Estero Piduco
        [-71.6940, -35.4378],  # 18: Ribera Sector Culenar Norte
        [-71.6965, -35.4415],  # 19: Meandro Culenar Centro
        [-71.6992, -35.4452],  # 20: Ribera Culenar Sur
        [-71.7022, -35.4490],  # 21: Tramo Bajo El Bosque
        [-71.7055, -35.4530],  # 22: Aproximación Puente Ramal
        [-71.7090, -35.4570],  # 23: Salida Sur Tramo Urbano
    ]

    ruta = Path(salida_json)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(eje_calibrado, f, indent=2)

    print(f"[OK] Eje georreferenciado guardado ({len(eje_calibrado)} vértices) en: {ruta.resolve()}")


if __name__ == "__main__":
    generar_eje_rio_claro_calibrado()