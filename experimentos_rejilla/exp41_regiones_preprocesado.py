"""Rejilla de crecimiento de regiones, fase 2: preprocesado.

Las dos mejores configuraciones de la fase 1 se prueban con los cuatro
preprocesados comunes (P0 a P3).
"""

from src.preprocesado.variantes import PREPROCESADOS

# las dos mejores configuraciones de exp40
MEJORES = {
    "H_t3_geo100": ("crecimiento", {"color": "H", "tolerancia": 3, "iteraciones": 25, "geometrico": True, "factor": 1.0}),
    "H_t5_geo100": ("crecimiento", {"color": "H", "tolerancia": 5, "iteraciones": 25, "geometrico": True, "factor": 1.0}),
}

# cada una con cada uno de los preprocesados comunes
EXPERIMENTOS = [
    {
        "nombre": f"exp41_reg_{id_modelo}_{id_pre}",
        "descripcion": f"Crecimiento {id_modelo} con preprocesado {id_pre}",
        "preprocesado": pasos,
        "modelo": modelo,
    }
    for id_modelo, modelo in MEJORES.items()
    for id_pre, pasos in PREPROCESADOS.items()
]
