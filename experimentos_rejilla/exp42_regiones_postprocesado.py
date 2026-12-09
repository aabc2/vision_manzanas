"""Rejilla de crecimiento de regiones, fase 3: postprocesado.

La mejor combinación de modelo y preprocesado de la fase 2 se prueba con
varios postprocesados.
"""

from src.preprocesado.variantes import PREPROCESADOS

# mejor modelo y mejor preprocesado de exp41
MODELO = ("crecimiento", {"color": "H", "tolerancia": 3, "iteraciones": 25, "geometrico": True, "factor": 1.0})
PREPROCESADO = PREPROCESADOS["P0_sin"]

# postprocesados que se prueban
POSTPROCESADOS = {
    "sin": [],
    "apertura5": [("apertura", {"k": 5})],
    "apertura5_area80": [("apertura", {"k": 5}), ("filtrar_area", {"minima": 80})],
    "apertura5_cierre5_area80": [("apertura", {"k": 5}), ("cierre", {"k": 5}), ("filtrar_area", {"minima": 80})],
}

EXPERIMENTOS = [
    {
        "nombre": f"exp42_reg_post_{id_post}",
        "descripcion": f"Mejor crecimiento de regiones con postprocesado {id_post}",
        "preprocesado": PREPROCESADO,
        "modelo": MODELO,
        "postprocesado": pasos,
    }
    for id_post, pasos in POSTPROCESADOS.items()
]
