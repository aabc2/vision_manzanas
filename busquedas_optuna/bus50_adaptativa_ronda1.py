"""Búsqueda con Optuna de la umbralización adaptativa, ronda 1.

Optuna ajusta a la vez preprocesado, modelo y postprocesado con las imágenes
de ajuste. Rangos elegidos a partir de la rejilla (exp50-exp52):
    - canal: Cr, b* o sus combinaciones (gris se descarta porque fue el peor).
    - bloque: de 51 a 501, impar. Tiene que ser más grande que una manzana.
    - C: de -50 a 0. Negativo para que el píxel tenga que superar la media de su zona.
    - k: solo para niblack.

Uso:
    uv run python scripts/optimizar.py bus50 --pruebas 150
    uv run python scripts/optimizar.py bus50 --evaluar-test     # al final
"""

from src.optimizacion import sugerir_postprocesado, sugerir_preprocesado

# canal o combinación de canales -> modelo y sus parámetros fijos
CANALES = {
    "Cr": ("adaptativa", {"canal": "Cr"}),
    "b": ("adaptativa", {"canal": "b"}),
    "Cr_and_b": ("adaptativa_combinada", {"canales": ("Cr", "b"), "operacion": "and"}),
    "Cr_or_b": ("adaptativa_combinada", {"canales": ("Cr", "b"), "operacion": "or"}),
}


def espacio(trial):
    """Define los valores que puede probar Optuna en cada prueba.

    Parámetros:
        trial (optuna.Trial): prueba actual de Optuna.

    Devuelve:
        dict: experimento con el formato de src/evaluacion.py.
    """
    modelo, params = CANALES[trial.suggest_categorical("canal", list(CANALES))]
    params = dict(params)  # copia para no modificar el diccionario de arriba
    params["metodo"] = trial.suggest_categorical("metodo", ["media", "gaussiana", "niblack"])
    params["bloque"] = trial.suggest_int("bloque", 51, 501, step=2)
    params["C"] = trial.suggest_int("C", -50, 0)
    # k solo tiene sentido con niblack
    if params["metodo"] == "niblack":
        params["k"] = trial.suggest_float("k", 0.0, 1.5)
    return {
        "preprocesado": sugerir_preprocesado(trial),
        "modelo": (modelo, params),
        "postprocesado": sugerir_postprocesado(trial),
    }
