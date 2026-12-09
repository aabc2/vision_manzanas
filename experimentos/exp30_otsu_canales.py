CANALES = [("gris", False), ("Cr", False), ("a", False), ("b", False), ("S", False), ("H", True)]
VARIANTES = ["clasico", "multi", "iterado"]

EXPERIMENTOS = [
    {
        "nombre": f"exp30_otsu_{variante}_{canal}",
        "descripcion": f"Otsu {variante} sobre el canal {canal}",
        "preprocesado": [],
        "modelo": ("otsu", {"canal": canal, "variante": variante, "invertir": invertir}),
    }
    for variante in VARIANTES
    for canal, invertir in CANALES
]

EXPERIMENTOS += [
    {
        "nombre": f"exp30_otsu_{variante}_Cr_{operacion}_b",
        "descripcion": f"Otsu {variante} en Cr y b*, combinados con {operacion.upper()}",
        "preprocesado": [],
        "modelo": ("otsu_combinado", {"canales": ("Cr", "b"), "operacion": operacion, "variante": variante}),
    }
    for variante in VARIANTES
    for operacion in ("and", "or")
]
