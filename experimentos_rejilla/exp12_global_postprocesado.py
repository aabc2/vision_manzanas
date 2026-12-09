"""Rejilla de umbral global, fase 3: postprocesado.

La mejor combinación de modelo y preprocesado de la fase 2 se prueba con
varios postprocesados.
"""

from src.preprocesado.variantes import PREPROCESADOS


# mejor modelo y mejor preprocesado de exp11
MEJOR_MODELO = {
    "canal": "Cr",
    "minimo": 135,
    "canal2": "b",
    "minimo2": 140,
    "operacion": "and"
}

MEJOR_PRE = "P2_bilateral"

# postprocesados que se prueban
POST = {
    "ninguno": [],
    "apertura3": [("apertura", {"k": 3})],
    "cierre5": [("cierre", {"k": 5})],
    "area100": [("filtrar_area", {"minima": 100})],
    "apertura3_cierre5_area100": [
        ("apertura", {"k": 3}), ("cierre", {"k": 5}),
        ("filtrar_area", {"minima": 100}),
    ],
}
EXPERIMENTOS = [
    {"nombre": f"exp12_global_{nombre}",
     "descripcion": f"Postprocesado {nombre}",
     "preprocesado": PREPROCESADOS[MEJOR_PRE],
     "modelo": ("umbral_global", MEJOR_MODELO),
     "postprocesado": pasos, "escala": 1.0}
    for nombre, pasos in POST.items()
]
