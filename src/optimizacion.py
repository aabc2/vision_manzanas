"""Búsqueda de hiperparámetros con Optuna.

En la rejilla (experimentos_rejilla/) probábamos a mano una lista cerrada de
combinaciones. Optuna elige la siguiente combinación según cómo fueron las
anteriores (muestreador TPE), así puede buscar en rangos continuos y ajustar a
la vez preprocesado, modelo y postprocesado.

Cada búsqueda es un archivo busquedas_optuna/busXX_*.py con una función
espacio(trial) que devuelve un experimento con el mismo formato que en
src/evaluacion.py. El preprocesado y el postprocesado se eligen con
sugerir_preprocesado() y sugerir_postprocesado(), que son comunes a todos.

Protocolo:
    - Optuna solo ve las 80 imágenes de ajuste (4 folds). La nota de cada prueba
      es la media del Dice de los 4 folds (dice_cv).
    - Al acabar, la mejor configuración se mide una vez en las 20 de validación
      (dice_val). Optuna no las ha visto, así que esa nota es más fiable.
    - El test se usa solo al final, con --evaluar-test.
    - Se maximiza el Dice (la exactitud no sirve porque el fondo es ~95 %).

Para que vaya más rápido, las imágenes se cargan una sola vez y cada
preprocesado se calcula una sola vez. Además, si una prueba va peor que la
mediana después de algún fold, Optuna la abandona (poda).
"""

import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import optuna

from src import datos, metricas, modelos, postprocesado
from src import evaluacion
from src.evaluacion import PROTOCOLO, resumen_folds
from src.preprocesado import aplicar as preprocesar
from src.preprocesado import describir as describir_pre
from src.preprocesado import redimensionar
from src.preprocesado.variantes import PREPROCESADOS

DIR_OPTUNA = datos.RAIZ / "resultados" / "optuna"
# métricas que se guardan en cada prueba además del Dice
CLAVES_ATRIBUTOS = ("std_dice_folds", "media_iou", "media_precision", "media_recall", "std_dice", "tiempo_medio_s")
DIR_MEJORES = datos.RAIZ / "busquedas_optuna" / "mejores"
RUTA_BD = DIR_OPTUNA / "estudios.db"


# ---- espacio de búsqueda común (preprocesado y postprocesado) ----

def sugerir_preprocesado(trial):
    """Hace que Optuna elija uno de los preprocesados comunes P0-P3.

    Parámetros:
        trial (optuna.Trial): prueba actual de Optuna.

    Devuelve:
        list: pasos de preprocesado elegidos.
    """
    nombre = trial.suggest_categorical("preprocesado", list(PREPROCESADOS))
    return PREPROCESADOS[nombre]


def sugerir_postprocesado(trial):
    """Hace que Optuna elija apertura, cierre y área mínima (0 = no se aplica).

    Apertura y cierre con k impar de 3 a 9, y área de 0 a 400 px de 20 en 20.

    Parámetros:
        trial (optuna.Trial): prueba actual de Optuna.

    Devuelve:
        list: pasos de postprocesado elegidos (puede estar vacía).
    """
    pasos = []
    k_apertura = trial.suggest_categorical("post_apertura", [0, 3, 5, 7, 9])
    k_cierre = trial.suggest_categorical("post_cierre", [0, 3, 5, 7, 9])
    area = trial.suggest_int("post_area", 0, 400, step=20)
    if k_apertura:
        pasos.append(("apertura", {"k": k_apertura}))
    if k_cierre:
        pasos.append(("cierre", {"k": k_cierre}))
    if area:
        pasos.append(("filtrar_area", {"minima": area}))
    return pasos


# ---- evaluación con las imágenes en memoria ----

class DatosEnMemoria:
    """Imágenes y máscaras de ajuste (80, en 4 folds) cargadas en memoria.

    Las de validación no se cargan aquí para que Optuna no las vea.
    """

    def __init__(self, verbose=True):
        """Carga las imágenes de ajuste ordenadas por fold.

        Parámetros:
            verbose (bool): si es True muestra cuántas imágenes se han cargado.
        """
        inicio = time.perf_counter()
        # ordenadas por fold para poder avisar a Optuna al terminar cada uno
        self.folds = datos.folds_ajuste()
        self.nombres = [n for f in self.folds for n in f]
        self.fold = [i for i, f in enumerate(self.folds) for _ in f]
        parejas = [datos.cargar_pareja(n) for n in self.nombres]
        self.imagenes = [p[0] for p in parejas]
        self.mascaras = [p[1] for p in parejas]
        # preprocesados ya calculados, para no repetirlos en cada prueba
        self._cache = {}
        if verbose:
            print(f"{len(self.nombres)} imágenes de ajuste ({len(self.folds)} folds de "
                  f"{', '.join(str(len(f)) for f in self.folds)}) cargadas en {time.perf_counter() - inicio:.1f} s; "
                  f"las {len(datos.nombres('validacion'))} de validación no se usan en la búsqueda")

    def preprocesadas(self, pasos):
        """Devuelve las imágenes con un preprocesado, calculándolo solo la primera vez.

        Parámetros:
            pasos (list): pasos de preprocesado.

        Devuelve:
            list: imágenes BGR preprocesadas.
        """
        clave = describir_pre(pasos)
        if clave not in self._cache:
            self._cache[clave] = [preprocesar(img, pasos) for img in self.imagenes]
        return self._cache[clave]


def evaluar(config, datos_mem, trial=None):
    """Evalúa un experimento sobre las imágenes en memoria (validación cruzada).

    Si se pasa trial, al acabar cada fold se le pasa el Dice a Optuna por si
    quiere podar la prueba.

    Parámetros:
        config (dict): experimento con el formato de src/evaluacion.py.
        datos_mem (DatosEnMemoria): imágenes de ajuste cargadas.
        trial (optuna.Trial o None): prueba actual, para la poda.

    Devuelve:
        dict: medias por imagen y el Dice de cada fold.

    Errores:
        optuna.TrialPruned: si Optuna decide abandonar la prueba.
    """
    modelo, params = config["modelo"]
    if modelos.es_entrenable(modelo):
        raise ValueError("la búsqueda con Optuna es para métodos sin entrenamiento")
    segmentar = modelos.preparar(modelo, params)
    pasos_post = config.get("postprocesado", [])
    escala = config.get("escala", 1.0)

    filas = []
    inicio = time.perf_counter()
    for i, (entrada, referencia) in enumerate(zip(datos_mem.preprocesadas(config["preprocesado"]),
                                                  datos_mem.mascaras), 1):
        alto, ancho = referencia.shape
        if escala < 1:
            entrada = redimensionar(entrada, escala)
        prediccion = np.where(segmentar(entrada) > 0, 255, 0).astype(np.uint8)
        if prediccion.shape != (alto, ancho):
            prediccion = redimensionar(prediccion, tamano=(ancho, alto), es_mascara=True)
        prediccion = postprocesado.aplicar(prediccion, pasos_post)
        fila = metricas.calcular(prediccion, referencia)
        fila["fold"] = datos_mem.fold[i - 1]
        filas.append(fila)

        # se termina un fold si es la última imagen o la siguiente es de otro fold
        fin_de_fold = i == len(datos_mem.fold) or datos_mem.fold[i] != fila["fold"]
        if trial is not None and fin_de_fold:
            parcial = resumen_folds(filas)["media_dice_folds"]
            trial.report(parcial, step=fila["fold"] + 1)
            if trial.should_prune():
                raise optuna.TrialPruned()

    resumen = metricas.agregar(filas)
    resumen.update(resumen_folds(filas))
    resumen["tiempo_medio_s"] = (time.perf_counter() - inicio) / len(filas)
    return resumen


# ---- estudio de Optuna ----

def crear_estudio(nombre, semilla=0, podar=True, nuevo=False):
    """Crea o carga un estudio de Optuna guardado en resultados/optuna/estudios.db.

    Como se guarda en disco, una búsqueda se puede parar y continuar otro día.

    Parámetros:
        nombre (str): nombre de la búsqueda, por ejemplo "bus50_adaptativa_ronda1".
        semilla (int): semilla del muestreador, para que sea reproducible.
        podar (bool): si es True se abandonan las pruebas que van mal.
        nuevo (bool): si es True se borra el estudio guardado y se empieza de cero.

    Devuelve:
        optuna.Study: el estudio listo para optimizar.

    Errores:
        RuntimeError: si el estudio guardado es de un protocolo anterior.
    """
    DIR_OPTUNA.mkdir(parents=True, exist_ok=True)
    almacen = f"sqlite:///{RUTA_BD.as_posix()}"
    if nuevo:
        try:
            optuna.delete_study(study_name=nombre, storage=almacen)
        except KeyError:
            pass
    estudio = optuna.create_study(
        study_name=nombre,
        storage=almacen,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=semilla),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1) if podar
        else optuna.pruners.NopPruner(),
    )
    # un estudio hecho con otro protocolo no se puede continuar (las notas no son comparables)
    if estudio.trials and estudio.user_attrs.get("protocolo") != PROTOCOLO:
        raise RuntimeError(
            f"el estudio '{nombre}' se hizo con un protocolo anterior "
            f"({estudio.user_attrs.get('protocolo', 'partición 70/30')}); el actual es {PROTOCOLO}. "
            f"Empieza de cero con: uv run python scripts/optimizar.py {nombre} --nuevo"
        )
    estudio.set_user_attr("protocolo", PROTOCOLO)
    return estudio


def objetivo(espacio, datos_mem):
    """Crea la función que maximiza Optuna: la media del Dice de los 4 folds de ajuste.

    Parámetros:
        espacio (callable): función espacio(trial) de la búsqueda.
        datos_mem (DatosEnMemoria): imágenes de ajuste cargadas.

    Devuelve:
        callable: función que recibe un trial y devuelve su Dice.
    """
    def funcion(trial):
        """Evalúa una prueba y guarda sus métricas y su configuración en el trial."""
        config = espacio(trial)
        resumen = evaluar(config, datos_mem, trial=trial)
        for clave in CLAVES_ATRIBUTOS:
            if clave in resumen:
                trial.set_user_attr(clave, float(resumen[clave]))
        trial.set_user_attr("dice_por_fold", [round(d, 4) for d in resumen["dice_por_fold"]])
        # se guarda como texto para poder recuperar luego el experimento completo
        trial.set_user_attr("config", json.dumps(config, default=str, ensure_ascii=False))
        return float(resumen["media_dice_folds"])
    return funcion


def config_de_prueba(trial):
    """Recupera el experimento completo de una prueba de Optuna.

    Parámetros:
        trial (optuna.trial.FrozenTrial): prueba ya terminada.

    Devuelve:
        dict: experimento con el formato de src/evaluacion.py.
    """
    config = json.loads(trial.user_attrs["config"])
    # json convierte las tuplas en listas, aquí se vuelven a pasar a tuplas
    config["modelo"] = tuple(config["modelo"])
    config["preprocesado"] = [tuple(p) for p in config["preprocesado"]]
    config["postprocesado"] = [tuple(p) for p in config.get("postprocesado", [])]
    return config


# ---- resultados: csv, mejor configuración y figuras ----

def guardar_resultados(estudio):
    """Guarda los resultados de una búsqueda.

    En resultados/optuna/<nombre>/ se guardan pruebas.csv, mejor.json y las
    figuras. La mejor configuración también se copia en
    busquedas_optuna/mejores/<nombre>.json, que es la que se sube a git.

    Parámetros:
        estudio (optuna.Study): estudio con las pruebas hechas.

    Devuelve:
        dict: información de la mejor prueba (lo mismo que mejor.json).
    """
    nombre = estudio.study_name
    carpeta = DIR_OPTUNA / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    pruebas = estudio.get_trials(deepcopy=False)
    completas = [t for t in pruebas if t.state == optuna.trial.TrialState.COMPLETE]
    if not completas:
        raise RuntimeError("ninguna prueba ha terminado; no hay nada que guardar")

    # 1. todas las pruebas, ordenadas por Dice
    claves_param = sorted({k for t in pruebas for k in t.params})
    claves_attr = list(CLAVES_ATRIBUTOS)
    with open(carpeta / "pruebas.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(["prueba", "estado", "dice_cv"] + claves_attr + ["dice_por_fold"] + claves_param)
        for t in sorted(pruebas, key=lambda t: -(t.value if t.value is not None else -1)):
            escritor.writerow([t.number, t.state.name, t.value]
                              + [t.user_attrs.get(k) for k in claves_attr]
                              + [" ".join(str(d) for d in t.user_attrs.get("dice_por_fold", []))]
                              + [t.params.get(k) for k in claves_param])

    # 2. la mejor, y su nota en validación
    mejor = estudio.best_trial
    validacion = evaluar_validacion(nombre, config_de_prueba(mejor))
    salida = {
        "busqueda": nombre,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "protocolo": PROTOCOLO,
        "validacion": (f"Optuna: validación cruzada con {len(datos.folds_ajuste())} folds sobre "
                       f"{len(datos.nombres('ajuste'))} imágenes de ajuste; la mejor se mide una vez en "
                       f"{len(datos.nombres('validacion'))} de validación (fold {datos.fold_validacion()})"),
        "pruebas_completas": len(completas),
        "pruebas_podadas": sum(t.state == optuna.trial.TrialState.PRUNED for t in pruebas),
        "mejor_prueba": mejor.number,
        "dice_cv": mejor.value,
        "dice_por_fold": mejor.user_attrs.get("dice_por_fold"),
        "metricas_cv": {k: mejor.user_attrs.get(k) for k in claves_attr},
        "dice_val": validacion["media_dice"],
        "metricas_val": {k: validacion[k] for k in ("std_dice", "media_iou", "media_precision", "media_recall")},
        "parametros": mejor.params,
        "config": config_de_prueba(mejor),
    }
    for ruta in (carpeta / "mejor.json", DIR_MEJORES / f"{nombre}.json"):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(salida, f, indent=2, ensure_ascii=False, default=str)

    # 3. figuras
    _figura_historia(pruebas, carpeta / "historia.png", nombre)
    _figura_parametros(completas, claves_param, carpeta / "parametros.png", nombre)
    _figura_importancia(estudio, carpeta / "importancia.png", nombre)
    return salida


def evaluar_validacion(nombre, config):
    """Mide una configuración en las 20 imágenes de validación.

    Usa el mismo código que la evaluación de test (evaluacion.ejecutar) y
    guarda el resultado en resultados/<busqueda>_mejor__validacion/.

    Parámetros:
        nombre (str): nombre de la búsqueda.
        config (dict): mejor configuración encontrada.

    Devuelve:
        dict: resumen de métricas en validación.
    """
    config = dict(config, nombre=f"{nombre}_mejor",
                  descripcion="Mejor configuración de Optuna, medida en validación")
    salida = evaluacion.ejecutar(config, conjunto="validacion", guardar_figuras=False, verbose=False)
    return salida["resumen"]


def _figura_historia(pruebas, ruta, titulo):
    """Dibuja el Dice de cada prueba y el mejor conseguido hasta ese momento.

    Parámetros:
        pruebas (list): todas las pruebas del estudio.
        ruta (Path): archivo donde se guarda la figura.
        titulo (str): nombre de la búsqueda.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, eje = plt.subplots(figsize=(8, 4))
    completas = [t for t in pruebas if t.state == optuna.trial.TrialState.COMPLETE]
    podadas = [t for t in pruebas if t.state == optuna.trial.TrialState.PRUNED]
    if podadas:
        # de las podadas se pinta el Dice del último fold que llegaron a hacer
        eje.scatter([t.number for t in podadas], [t.intermediate_values[max(t.intermediate_values)]
                                                  if t.intermediate_values else 0 for t in podadas],
                    s=12, color="0.75", label="podada (Dice parcial)")
    eje.scatter([t.number for t in completas], [t.value for t in completas], s=14, label="completa")
    numeros = sorted(t.number for t in completas)
    valores = {t.number: t.value for t in completas}
    acumulado = np.maximum.accumulate([valores[n] for n in numeros])
    eje.step(numeros, acumulado, where="post", color="C3", label="mejor hasta ahora")
    eje.set_xlabel("prueba")
    eje.set_ylabel("Dice (media de los folds de ajuste)")
    eje.set_title(f"{titulo}: historia de la búsqueda")
    eje.legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


def _figura_parametros(completas, claves, ruta, titulo):
    """Dibuja el Dice frente a cada parámetro, una gráfica por parámetro.

    Parámetros:
        completas (list): pruebas terminadas.
        claves (list): nombres de los parámetros.
        ruta (Path): archivo donde se guarda la figura.
        titulo (str): nombre de la búsqueda.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columnas = 3
    filas = int(np.ceil(len(claves) / columnas))
    fig, ejes = plt.subplots(filas, columnas, figsize=(4 * columnas, 3 * filas), squeeze=False)
    rng = np.random.default_rng(0)
    for eje, clave in zip(ejes.flat, claves):
        puntos = [(t.params[clave], t.value) for t in completas if clave in t.params]
        valores = [p[0] for p in puntos]
        dices = [p[1] for p in puntos]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in valores):
            eje.scatter(valores, dices, s=10, alpha=0.6)
        else:  # categórico: una columna por valor, con algo de ruido en x para que no se solapen
            categorias = sorted({str(v) for v in valores})
            x = [categorias.index(str(v)) + rng.uniform(-0.15, 0.15) for v in valores]
            eje.scatter(x, dices, s=10, alpha=0.6)
            eje.set_xticks(range(len(categorias)), categorias, rotation=30, ha="right", fontsize=8)
        eje.set_title(clave, fontsize=10)
        eje.set_ylabel("Dice")
    # se ocultan los huecos que sobran en la última fila
    for eje in list(ejes.flat)[len(claves):]:
        eje.axis("off")
    fig.suptitle(f"{titulo}: Dice frente a cada parámetro")
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


def _figura_importancia(estudio, ruta, titulo):
    """Dibuja la importancia de cada parámetro según Optuna (fANOVA).

    Solo se usan los parámetros que aparecen en todas las pruebas. Los
    condicionales (como pasos o percentil) se quitan porque, si no, la gráfica
    da una importancia que no es real.

    Parámetros:
        estudio (optuna.Study): estudio con las pruebas hechas.
        ruta (Path): archivo donde se guarda la figura.
        titulo (str): nombre de la búsqueda.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    completas = estudio.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    comunes = sorted(set.intersection(*(set(t.params) for t in completas))) if completas else []
    try:
        importancias = optuna.importance.get_param_importances(estudio, params=comunes)
    except (RuntimeError, ValueError):
        return  # con muy pocas pruebas completas no se puede calcular
    nombres = list(importancias)[::-1]
    fig, eje = plt.subplots(figsize=(7, 0.4 * len(nombres) + 1.2))
    eje.barh(nombres, [importancias[n] for n in nombres])
    eje.set_xlabel("importancia relativa")
    eje.set_title(f"{titulo}: importancia de cada parámetro")
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


def cargar_mejor(nombre):
    """Lee la mejor configuración de una búsqueda desde busquedas_optuna/mejores/.

    Parámetros:
        nombre (str): nombre de la búsqueda.

    Devuelve:
        tuple: (contenido completo del json, experimento listo para ejecutar).
    """
    ruta = DIR_MEJORES / f"{nombre}.json"
    if not ruta.exists():
        raise FileNotFoundError(f"no existe {ruta.relative_to(datos.RAIZ)}. "
                                f"Lanza antes: uv run python scripts/optimizar.py {nombre}")
    with open(ruta, encoding="utf-8") as f:
        salida = json.load(f)
    config = salida["config"]
    # json convierte las tuplas en listas, aquí se vuelven a pasar a tuplas
    config["modelo"] = tuple(config["modelo"])
    config["preprocesado"] = [tuple(p) for p in config["preprocesado"]]
    config["postprocesado"] = [tuple(p) for p in config.get("postprocesado", [])]
    return salida, config
