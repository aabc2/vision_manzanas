"""Rejilla de K-means, fase 1: características, K y regla de selección.

En esta fase no hay preprocesado ni postprocesado.

Después de la primera ejecución ampliamos la rejilla, solo con Cr_b porque fue
claramente lo mejor:
    - max_Cr y max_suma tenían el pico en K = 6, pero K = 7 no se había probado.
    - relativa mejoraba al subir K, y su mejor margen (30) era el mayor probado.
"""

# valores que se prueban de cada parámetro
CARACTERISTICAS = ["bgr", "lab", "ab", "Cr_b"]
KS = [3, 4, 5, 6, 8]
SELECCIONES = ["max_Cr", "max_suma", "max_Cr_o_max_b"]

# selecciones de un solo clúster, con todas las características y varios K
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

# selección relativa, solo con las características sin brillo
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

# ampliación con K = 7 (ver arriba)
EXPERIMENTOS += [
    {
        "nombre": f"exp60_kmeans_Cr_b_k7_{sel}",
        "descripcion": f"K-means sobre Cr_b, K = 7, selección {sel} (ampliación)",
        "preprocesado": [],
        "modelo": ("kmeans", {"caracteristicas": "Cr_b", "k": 7, "seleccion": sel}),
    }
    for sel in ("max_Cr", "max_suma")
]
# ampliación de la selección relativa con K y márgenes más grandes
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
