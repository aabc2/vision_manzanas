"""Crecimiento de regiones con Optuna, ronda 2 (rangos estrechados a partir de bus40).

Lo que enseñó la ronda 1 (validación cruzada en train, mejor Dice 0.557):
    - color: H gana claramente (a*b* y Cr/b* quedan en 0.39-0.55), así que se fija.
    - factor > 1.15 empeora (~0.45-0.48): rango 1.0-1.15.
    - iteraciones < 20 empeora; de 20 a 40 es plano.
    - percentil < 3 deja pocas semillas (0.39-0.45); 3.5-7.5 es plano.
    - tolerancia_H: plana entre 2.5 y 7.5.
    - semillas de Otsu con H: solo una prueba en la ronda 1 (podada con 0.537). Con el
      color fijo, Optuna puede compararlas de verdad con las de percentil.

Uso:
    uv run python scripts/optimizar.py bus41 --pruebas 60
    uv run python scripts/optimizar.py bus41 --evaluar-test     # al final, solo la ronda elegida
"""

from src.optimizacion import sugerir_postprocesado, sugerir_preprocesado


def espacio(trial):
    params = {"geometrico": True, "color": "H"}
    params["tolerancia"] = trial.suggest_float("tolerancia_H", 2.5, 8.0)
    params["factor"] = trial.suggest_float("factor", 1.0, 1.15)
    params["iteraciones"] = trial.suggest_int("iteraciones", 20, 40)
    params["semillas"] = trial.suggest_categorical("semillas", ["otsu", "percentil"])
    if params["semillas"] == "percentil":
        params["percentil"] = trial.suggest_float("percentil", 3.5, 7.5)
    return {
        "preprocesado": sugerir_preprocesado(trial),
        "modelo": ("crecimiento", params),
        "postprocesado": sugerir_postprocesado(trial),
    }