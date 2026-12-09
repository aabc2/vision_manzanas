from src.preprocesado.variantes import PREPROCESADOS

MEJORES = {
    "iterado_Cr_and_b": ("otsu_combinado", {"canales": ("Cr", "b"), "operacion": "and", "variante": "iterado"}),
    "multi_Cr_and_b": ("otsu_combinado", {"canales": ("Cr", "b"), "operacion": "and", "variante": "multi"}),
}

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
