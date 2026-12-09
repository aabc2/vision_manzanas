"""Rejilla de Otsu, fase 3: postprocesado.

La mejor combinación de modelo y preprocesado de la fase 2 se prueba con
varios postprocesados.
"""

from src.preprocesado.variantes import PREPROCESADOS

# mejor modelo y mejor preprocesado de exp31
MODELO = ("otsu_combinado", {"canales": ("Cr", "b"), "operacion": "and", "variante": "iterado"})
PREPROCESADO = PREPROCESADOS["P2_bilateral"]

# postprocesados que se prueban
POSTPROCESADOS = {
    "sin": [],
    "apertura5": [("apertura", {"k": 5})],
    "apertura5_area80": [("apertura", {"k": 5}), ("filtrar_area", {"minima": 80})],
    "apertura5_cierre5_area80": [("apertura", {"k": 5}), ("cierre", {"k": 5}), ("filtrar_area", {"minima": 80})],
}

EXPERIMENTOS = [
    {
        "nombre": f"exp32_otsu_post_{id_post}",
        "descripcion": f"Mejor Otsu con postprocesado {id_post}",
        "preprocesado": PREPROCESADO,
        "modelo": MODELO,
        "postprocesado": pasos,
    }
    for id_post, pasos in POSTPROCESADOS.items()
]
