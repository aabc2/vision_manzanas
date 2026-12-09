"""Rejilla de watershed, fase 2: preprocesado.

Las dos mejores configuraciones de la fase 1 se prueban con los cuatro
preprocesados comunes (P0 a P3).
"""

from src.preprocesado.variantes import PREPROCESADOS

# las dos mejores configuraciones de exp20
CANDIDATAS = [
    {
        "umbral_cr": 160,
        "umbral_b": 160,
        "semillas": "distancia",
        "distancia_rel": 0.40
    },
    {
        "umbral_cr": 160,
        "umbral_b": 160,
        "semillas": "distancia",
        "distancia_rel": 0.25
    },
]

# cada candidata con cada uno de los preprocesados comunes
EXPERIMENTOS = [
    {
        "nombre": f"exp21_watershed_c{i}_{nombre_pre}",
        "descripcion": f"Candidata {i} con {nombre_pre}",
        "preprocesado": pasos,
        "modelo": ("watershed", parametros),
        "postprocesado": [],
        "escala": 0.5,
    }
    for i, parametros in enumerate(CANDIDATAS, 1)
    for nombre_pre, pasos in PREPROCESADOS.items()
]
