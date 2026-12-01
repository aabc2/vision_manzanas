"""Otsu con Optuna (alternativa a exp30-exp32).

Optuna ajusta a la vez preprocesado, modelo y postprocesado, sobre TRAIN.
Rangos elegidos a partir de lo que enseñó la rejilla (exp30):
    - canal: Cr, b* o sus combinaciones (gris descartado: fue el peor; a*, S y H también).
    - variante: clásico, multi-Otsu o iterado. Clásico fue con diferencia el peor,
      pero se deja para que Optuna lo confirme.
    - pasos: solo para la variante iterada (2 fue el valor probado en la rejilla).

Uso:
    uv run python scripts/optimizar.py bus30 --pruebas 150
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