"""Fase 3: reemplazar MEJOR_MODELO y MEJOR_PRE por los ganadores de exp21."""

from src.preprocesado.variantes import PREPROCESADOS


MEJOR_MODELO = {
    "umbral_cr": 160,
    "umbral_b": 160,
    "semillas": "distancia",
    "distancia_rel": 0.40
}

MEJOR_PRE = "P0_sin"

POST = {
    "ninguno": [],
    "cierre3": [("cierre", {"k": 3})],
    "cierre5": [("cierre", {"k": 5})],
    "area100": [("filtrar_area", {"minima": 100})],
    "cierre3_area100": [("cierre", {"k": 3}), ("filtrar_area", {"minima": 100})],
}
EXPERIMENTOS = [
    {"nombre": f"exp22_watershed_{nombre}",
     "descripcion": f"Postprocesado {nombre}",
     "preprocesado": PREPROCESADOS[MEJOR_PRE],
     "modelo": ("watershed", MEJOR_MODELO),
     "postprocesado": pasos, "escala": 0.5}
    for nombre, pasos in POST.items()
]
