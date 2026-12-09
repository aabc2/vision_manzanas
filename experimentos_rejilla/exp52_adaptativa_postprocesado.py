"""Rejilla de umbralización adaptativa, fase 3: postprocesado.

La mejor combinación de modelo y preprocesado de la fase 2 se prueba con los
postprocesados de Otsu y con dos más pensados para la adaptativa.
"""

from src.preprocesado.variantes import PREPROCESADOS

# mejor modelo y mejor preprocesado de exp51
MODELO = ("adaptativa_combinada", {
    "canales": ("Cr", "b"), "operacion": "or", "metodo": "media", "bloque": 301, "C": -30})
PREPROCESADO = PREPROCESADOS["P2_bilateral"]

POSTPROCESADOS = {
    # los mismos que en exp32 (Otsu)
    "sin": [],
    "apertura5": [("apertura", {"k": 5})],
    "apertura5_area80": [("apertura", {"k": 5}), ("filtrar_area", {"minima": 80})],
    "apertura5_cierre5_area80": [("apertura", {"k": 5}), ("cierre", {"k": 5}), ("filtrar_area", {"minima": 80})],
    # propios de la adaptativa
    "apertura7_cierre7_area80": [("apertura", {"k": 7}), ("cierre", {"k": 7}), ("filtrar_area", {"minima": 80})],
    "apertura5_cierre5_area200": [("apertura", {"k": 5}), ("cierre", {"k": 5}), ("filtrar_area", {"minima": 200})],
}

EXPERIMENTOS = [
    {
        "nombre": f"exp52_adapt_post_{id_post}",
        "descripcion": f"Mejor adaptativa con postprocesado {id_post}",
        "preprocesado": PREPROCESADO,
        "modelo": MODELO,
        "postprocesado": pasos,
    }
    for id_post, pasos in POSTPROCESADOS.items()
]
