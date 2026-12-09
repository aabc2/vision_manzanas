"""Rejilla de umbral global, fase 2: preprocesado.

Las dos mejores configuraciones de la fase 1 se prueban con los cuatro
preprocesados comunes (P0 a P3).
"""

from src.preprocesado.variantes import PREPROCESADOS

# las dos mejores configuraciones de exp10
CANDIDATAS = [
    {
        "canal": "Cr",
        "minimo": 135
    },
    {
        "canal": "Cr",
        "minimo": 135,
        "canal2": "b",
        "minimo2": 140,
        "operacion": "and"
    },
]

# cada candidata con cada uno de los preprocesados comunes
EXPERIMENTOS = [
    {
        "nombre": f"exp11_global_c{i}_{nombre_pre}",
        "descripcion": f"Candidata {i} con {nombre_pre}",
        "preprocesado": pasos,
        "modelo": ("umbral_global", parametros),
        "postprocesado": [],
        "escala": 1.0,
    }
    for i, parametros in enumerate(CANDIDATAS, 1)
    for nombre_pre, pasos in PREPROCESADOS.items()
]
