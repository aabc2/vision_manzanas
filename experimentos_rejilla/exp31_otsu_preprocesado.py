"""Rejilla de Otsu, fase 2: preprocesado.

Las dos mejores configuraciones de la fase 1 se prueban con los cuatro
preprocesados comunes (P0 a P3).
"""

from src.preprocesado.variantes import PREPROCESADOS

# las dos mejores configuraciones de exp30
MEJORES = {
    "iterado_Cr_and_b": ("otsu_combinado", {"canales": ("Cr", "b"), "operacion": "and", "variante": "iterado"}),
    "multi_Cr_and_b": ("otsu_combinado", {"canales": ("Cr", "b"), "operacion": "and", "variante": "multi"}),
}

# cada una con cada uno de los preprocesados comunes
EXPERIMENTOS = [
    {
        "nombre": f"exp31_otsu_{id_modelo}_{id_pre}",
        "descripcion": f"Otsu {id_modelo} con preprocesado {id_pre}",
        "preprocesado": pasos,
        "modelo": modelo,
    }
    for id_modelo, modelo in MEJORES.items()
    for id_pre, pasos in PREPROCESADOS.items()
]
