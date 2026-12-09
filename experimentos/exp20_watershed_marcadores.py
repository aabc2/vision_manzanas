"""Fase 1: semillas de Watershed y umbrales cromáticos, sin filtros externos."""

EXPERIMENTOS = []
for cr, b in ((140, 145), (150, 150), (160, 160)):
    for distancia in (0.25, 0.40, 0.55):
        EXPERIMENTOS.append({
            "nombre": f"exp20_watershed_dist_cr{cr}_b{b}_d{int(distancia*100)}",
            "descripcion": "Watershed con marcadores por distancia",
            "preprocesado": [],
            "modelo": ("watershed", {"umbral_cr": cr, "umbral_b": b,
                                     "semillas": "distancia", "distancia_rel": distancia}),
            "postprocesado": [], "escala": 0.5,
        })
for erosion in (3, 5, 7):
    EXPERIMENTOS.append({
        "nombre": f"exp20_watershed_erosion_{erosion}",
        "descripcion": "Watershed con marcadores por erosión",
        "preprocesado": [],
        "modelo": ("watershed", {"umbral_cr": 150, "umbral_b": 150,
                                 "semillas": "erosion", "erosion_k": erosion}),
        "postprocesado": [], "escala": 0.5,
    })
