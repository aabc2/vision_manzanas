"""Búsqueda de Otsu con Optuna.

Optuna ajusta a la vez preprocesado, modelo y postprocesado.
Rangos sacados de los experimentos a mano (exp30):
    - canal: Cr, b o combinaciones de los dos. Gris, a, S y H se quitan porque salieron peor.
    - variante: clásico, multi-Otsu o iterado. El clásico fue el peor, pero se deja para comprobarlo.
    - pasos: solo para el iterado.

Uso:
    uv run python scripts/optimizar.py bus30 --pruebas 300 --nuevo
    uv run python scripts/optimizar.py bus30 --evaluar-test     # al final
"""

from src.optimizacion import sugerir_postprocesado, sugerir_preprocesado

CANALES = {
    "Cr": ("otsu", {"canal": "Cr"}),
    "b": ("otsu", {"canal": "b"}),
    "Cr_and_b": ("otsu_combinado", {"canales": ("Cr", "b"), "operacion": "and"}),
    "Cr_or_b": ("otsu_combinado", {"canales": ("Cr", "b"), "operacion": "or"}),
}


def espacio(trial):
    modelo, params = CANALES[trial.suggest_categorical("canal", list(CANALES))]
    params = dict(params)
    params["variante"] = trial.suggest_categorical("variante", ["clasico", "multi", "iterado"])
    if params["variante"] == "iterado":
        params["pasos"] = trial.suggest_int("pasos", 2, 4)
    return {
        "preprocesado": sugerir_preprocesado(trial),
        "modelo": (modelo, params),
        "postprocesado": sugerir_postprocesado(trial),
    }