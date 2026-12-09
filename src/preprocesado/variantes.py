"""Preprocesados comunes que prueba cada método.

Los elegimos a partir del análisis de scripts/analizar_preprocesado.py. Todos
los modelos prueban los mismos cuatro (P0 a P3), así se pueden comparar.
"""

BILATERAL = ("bilateral", {"d": 9, "sigma_color": 75, "sigma_espacio": 75})

PREPROCESADOS = {
    "P0_sin": [],
    "P1_gaussiano": [("gaussiano", {"k": 5})],
    "P2_bilateral": [BILATERAL],
    "P3_bilateral_clahe": [BILATERAL, ("clahe", {"clip": 2.0, "rejilla": 8})],
}

# otros preprocesados que solo tienen sentido en casos concretos
OPCIONALES = {
    "gamma_07": [("gamma", {"valor": 0.7})],            # solo métodos que usen el canal S
    "roi_085": [("roi", {"y_fin": 0.85})],              # solo en el pipeline final
}
