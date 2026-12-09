"""Rejilla de Otsu, fase 1: canal y variante de Otsu.

Se prueban las tres variantes (clásico, multi e iterado) en varios canales, y
también en Cr y b* combinados. En esta fase no hay preprocesado ni postprocesado.
"""

# (canal, invertir): en H la manzana es más oscura que el fondo, por eso se invierte
CANALES = [("gris", False), ("Cr", False), ("a", False), ("b", False), ("S", False), ("H", True)]
VARIANTES = ["clasico", "multi", "iterado"]

# cada variante de Otsu en cada canal por separado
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

# cada variante en Cr y b* a la vez, combinados con and y con or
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
