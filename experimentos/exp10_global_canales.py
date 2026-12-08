"""Fase 1: canales, intervalos y combinaciones; solo train, sin filtros externos."""

EXPERIMENTOS = []

for nombre_canal, umbrales in {"gris": (90, 130, 170), "Cr": (135, 150, 165),
                               "a": (135, 150, 165), "b": (135, 150, 165)}.items():
    for minimo in umbrales:
        EXPERIMENTOS.append({
            "nombre": f"exp10_global_{nombre_canal}_{minimo}",
            "descripcion": f"Umbral fijo sobre {nombre_canal} con mínimo {minimo}",
            "preprocesado": [],
            "modelo": ("umbral_global", {"canal": nombre_canal, "minimo": minimo}),
            "postprocesado": [], "escala": 1.0,
        })

for operacion in ("or", "and"):
    for cr, b in ((135, 140), (150, 150), (165, 165)):
        EXPERIMENTOS.append({
            "nombre": f"exp10_global_Cr_{cr}_{operacion}_b_{b}",
            "descripcion": f"Intervalos Cr y b combinados con {operacion.upper()}",
            "preprocesado": [],
            "modelo": ("umbral_global", {"canal": "Cr", "minimo": cr,
                                          "canal2": "b", "minimo2": b, "operacion": operacion}),
            "postprocesado": [], "escala": 1.0,
        })
