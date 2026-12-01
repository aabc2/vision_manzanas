"""Crecimiento de regiones con Optuna (alternativa a exp40-exp42).

Optuna ajusta a la vez preprocesado, modelo y postprocesado, sobre TRAIN.
Rangos elegidos a partir de lo que enseñó la rejilla (exp40):
    - criterio geométrico siempre activado: sin él, el crecimiento se escapa al fondo
      (IoU de 0.32 a 0.15 según la tolerancia).
    - color: H (el mejor), a*b* o Cr/b*. La tolerancia depende de la escala de cada uno.
    - factor: ampliación del círculo envolvente, de 1.0 a 1.3.
    - semillas: Otsu iterado Cr AND b*, o percentil (con el 4 % funcionó casi igual).

Es más lento que Otsu (~0.3 s por imagen): con 100 imágenes, cada prueba tarda ~30 s.

Uso:
    uv run python scripts/optimizar.py bus40 --pruebas 60
    uv run python scripts/optimizar.py bus40 --evaluar-test     # al final
"""

from src.optimizacion import sugerir_postprocesado, sugerir_preprocesado


def espacio(trial):
    params = {"geometrico": True}
    params["color"] = trial.suggest_categorical("color", ["H", "ab", "Crb"])
    if params["color"] == "H":
        params["tolerancia"] = trial.suggest_float("tolerancia_H", 1.0, 10.0)
    else:
        params["tolerancia"] = trial.suggest_float("tolerancia_crominancia", 4.0, 20.0)
    params["factor"] = trial.suggest_float("factor", 1.0, 1.3)
    params["iteraciones"] = trial.suggest_int("iteraciones", 10, 40)
    params["semillas"] = trial.suggest_categorical("semillas", ["otsu", "percentil"])
    if params["semillas"] == "percentil":
        params["percentil"] = trial.suggest_float("percentil", 2.0, 8.0)
    return {
        "preprocesado": sugerir_preprocesado(trial),
        "modelo": ("crecimiento", params),
        "postprocesado": sugerir_postprocesado(trial),
    }