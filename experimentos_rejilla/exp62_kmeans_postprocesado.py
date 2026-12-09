"""Rejilla de K-means, fase 3: postprocesado.

La mejor combinación de modelo y preprocesado de la fase 2 se prueba con los
mismos postprocesados que la adaptativa.
"""

from src.preprocesado.variantes import PREPROCESADOS

# mejor modelo y mejor preprocesado de exp61
MODELO = ("kmeans", {"caracteristicas": "Cr_b", "k": 12, "seleccion": "relativa", "margen": 30})
PREPROCESADO = PREPROCESADOS["P2_bilateral"]

POSTPROCESADOS = {
    # los mismos que en exp32 (Otsu)
    "sin": [],
    "apertura5": [("apertura", {"k": 5})],
    "apertura5_area80": [("apertura", {"k": 5}), ("filtrar_area", {"minima": 80})],
    "apertura5_cierre5_area80": [("apertura", {"k": 5}), ("cierre", {"k": 5}), ("filtrar_area", {"minima": 80})],
    # los dos extra de la adaptativa (exp52)
    "apertura7_cierre7_area80": [("apertura", {"k": 7}), ("cierre", {"k": 7}), ("filtrar_area", {"minima": 80})],
    "apertura5_cierre5_area200": [("apertura", {"k": 5}), ("cierre", {"k": 5}), ("filtrar_area", {"minima": 200})],
}

EXPERIMENTOS = [
    {
        "nombre": f"exp62_kmeans_post_{id_post}",
        "descripcion": f"Mejor K-means con postprocesado {id_post}",
        "preprocesado": PREPROCESADO,
        "modelo": MODELO,
        "postprocesado": pasos,
    }
    for id_post, pasos in POSTPROCESADOS.items()
]
