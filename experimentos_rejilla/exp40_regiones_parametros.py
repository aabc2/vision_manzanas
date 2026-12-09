"""Rejilla de crecimiento de regiones, fase 1: criterio de color, tolerancia y geometría.

También se prueba cambiar las semillas de Otsu por las de percentil. En esta
fase no hay preprocesado ni postprocesado.
"""

# sin criterio geométrico, con el círculo mínimo y con el círculo un 15 % más grande
GEOMETRIA = {"sin_geo": {"geometrico": False}, "geo100": {"geometrico": True, "factor": 1.0},
             "geo115": {"geometrico": True, "factor": 1.15}}

# referencia: solo las semillas, para ver cuánto aporta crecer
EXPERIMENTOS = [
    {
        "nombre": "exp40_reg_solo_semillas",
        "descripcion": "Referencia: solo las semillas (Otsu iterado Cr AND b*), sin crecer",
        "preprocesado": [],
        "modelo": ("crecimiento", {"iteraciones": 0}),
    }
]

# criterio de color H con varias tolerancias, con y sin criterio geométrico
EXPERIMENTOS += [
    {
        "nombre": f"exp40_reg_H_t{tol}_{id_geo}",
        "descripcion": f"Crecimiento por tono H, tolerancia {tol}, {id_geo}",
        "preprocesado": [],
        "modelo": ("crecimiento", {"color": "H", "tolerancia": tol, "iteraciones": 25, **geo}),
    }
    for tol in (2, 3, 5, 8)
    for id_geo, geo in GEOMETRIA.items()
]

# criterios de color ab y Crb
EXPERIMENTOS += [
    {
        "nombre": f"exp40_reg_{color}_t{tol}_geo100",
        "descripcion": f"Crecimiento por {color}, tolerancia {tol}, con criterio geométrico",
        "preprocesado": [],
        "modelo": ("crecimiento", {"color": color, "tolerancia": tol, "iteraciones": 25, "geometrico": True, "factor": 1.0}),
    }
    for color in ("ab", "Crb")
    for tol in (6, 10, 15)
]

# semillas por percentil en vez de Otsu
EXPERIMENTOS += [
    {
        "nombre": f"exp40_reg_H_t3_geo100_semillas_p{p}",
        "descripcion": f"Como H t3 geo100, pero con semillas del {p} % superior de Cr y b* (sin Otsu)",
        "preprocesado": [],
        "modelo": ("crecimiento", {"color": "H", "tolerancia": 3, "iteraciones": 25, "geometrico": True,
                                    "factor": 1.0, "semillas": "percentil", "percentil": p}),
    }
    for p in (2, 4)
]
