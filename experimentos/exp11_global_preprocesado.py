
"""Fase 2: comparar preprocesamientos de umbralización global."""

from src.preprocesado.variantes import PREPROCESADOS

# Dos mejores configuraciones obtenidas en exp10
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
