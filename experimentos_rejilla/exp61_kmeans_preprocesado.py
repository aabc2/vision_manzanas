"""Rejilla de K-means, fase 2: preprocesado.

Las dos mejores configuraciones de la fase 1 se prueban con los cuatro
preprocesados comunes (P0 a P3).
"""

from src.preprocesado.variantes import PREPROCESADOS

# las dos mejores configuraciones de exp60
MEJORES = {
    "Cr_b_k7_max_suma": ("kmeans", {"caracteristicas": "Cr_b", "k": 7, "seleccion": "max_suma"}),
    "Cr_b_k12_relativa_m30": ("kmeans", {"caracteristicas": "Cr_b", "k": 12, "seleccion": "relativa", "margen": 30}),
}

# cada una con cada uno de los preprocesados comunes
EXPERIMENTOS = [
    {
        "nombre": f"exp61_kmeans_{id_modelo}_{id_pre}",
        "descripcion": f"K-means {id_modelo} con preprocesado {id_pre}",
        "preprocesado": pasos,
        "modelo": modelo,
    }
    for id_modelo, modelo in MEJORES.items()
    for id_pre, pasos in PREPROCESADOS.items()
]
