CARACTERISTICAS = ["bgr", "lab", "ab", "Cr_b"]
KS = [3, 4, 5, 6, 8]
SELECCIONES = ["max_Cr", "max_suma", "max_Cr_o_max_b"]

EXPERIMENTOS = [
    {
        "nombre": f"exp60_kmeans_{car}_k{k}_{sel}",
        "descripcion": f"K-means sobre {car}, K = {k}, selección {sel}",
        "preprocesado": [],
        "modelo": ("kmeans", {"caracteristicas": car, "k": k, "seleccion": sel}),
    }
    for car in CARACTERISTICAS
    for k in KS
    for sel in SELECCIONES
]

EXPERIMENTOS += [
    {
        "nombre": f"exp60_kmeans_{car}_k{k}_relativa_m{margen}",
        "descripcion": f"K-means sobre {car}, K = {k}, selección relativa con margen {margen}",
        "preprocesado": [],
        "modelo": ("kmeans", {"caracteristicas": car, "k": k, "seleccion": "relativa", "margen": margen}),
    }
    for car in ("ab", "Cr_b")
    for k in (4, 6, 8)
    for margen in (10, 20, 30)
]

# Ampliación tras la primera ejecución (solo Cr_b, que fue claramente lo mejor):
#   - max_Cr / max_suma tienen el pico en K = 6, pero K = 7 no se había probado.
#   - relativa mejora al subir K y su mejor margen (30) era el mayor probado.
EXPERIMENTOS += [
    {
        "nombre": f"exp60_kmeans_Cr_b_k7_{sel}",
        "descripcion": f"K-means sobre Cr_b, K = 7, selección {sel} (ampliación)",
        "preprocesado": [],
        "modelo": ("kmeans", {"caracteristicas": "Cr_b", "k": 7, "seleccion": sel}),
    }
    for sel in ("max_Cr", "max_suma")
]
EXPERIMENTOS += [
    {
        "nombre": f"exp60_kmeans_Cr_b_k{k}_relativa_m{margen}",
        "descripcion": f"K-means sobre Cr_b, K = {k}, selección relativa con margen {margen} (ampliación)",
        "preprocesado": [],
        "modelo": ("kmeans", {"caracteristicas": "Cr_b", "k": k, "seleccion": "relativa", "margen": margen}),
    }
    for k, margen in [(6, 40), (6, 50), (8, 40), (8, 50),
                      (10, 30), (10, 40), (10, 50), (12, 30), (12, 40), (12, 50)]
]