from src.preprocesado.variantes import PREPROCESADOS

MEJORES = {
    "Cr_b_k7_max_suma": ("kmeans", {"caracteristicas": "Cr_b", "k": 7, "seleccion": "max_suma"}),
    "Cr_b_k12_relativa_m30": ("kmeans", {"caracteristicas": "Cr_b", "k": 12, "seleccion": "relativa", "margen": 30}),
}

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